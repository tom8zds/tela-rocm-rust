//! Test-only FP64 reference for the known-signal HIP test. Run one stream at
//! a time, with channel-major convolutions, no chunking, and independent keys
//! and padding. Do not call the production weight loader, filter or packing.
use tela_core::MappedSafeTensors;

type Matrix = Vec<Vec<f64>>;

fn correlate(
    x: &[Vec<f64>],
    w: &[f32],
    bias: &[f32],
    stride: usize,
    dilation: usize,
    pad: usize,
) -> Matrix {
    let n = x[0].len();
    let taps = w.len() / (x.len() * bias.len());
    let mut y = Matrix::new();
    for (&b, filter) in bias.iter().zip(w.chunks_exact(x.len() * taps)) {
        let mut out = vec![f64::from(b); n / stride];
        for (src, kernel) in x.iter().zip(filter.chunks_exact(taps)) {
            for (k, &weight) in kernel.iter().enumerate() {
                let offset = k * dilation;
                let first = pad.saturating_sub(offset).div_ceil(stride);
                let start = first * stride + offset - pad;
                if start < n && first < out.len() {
                    for (v, &sample) in out[first..]
                        .iter_mut()
                        .zip(src[start..].iter().step_by(stride))
                    {
                        *v += f64::from(weight) * sample;
                    }
                }
            }
        }
        y.push(out);
    }
    y
}

fn add(x: &mut [f64], y: &[f64]) {
    assert_eq!(x.len(), y.len());
    for (v, r) in x.iter_mut().zip(y) {
        *v += r;
    }
}

// h3/audio_vae.cpp:117-143. Pad values listed explicitly for the five
// downsamplers, including stride 5 (three samples on the left).
fn encoder(st: &MappedSafeTensors, samples: Vec<f64>) -> Matrix {
    let layer = |x: &[Vec<f64>], name: &str, stride, dilation, pad| {
        let w = st.f32(&format!("encoder.block.{name}.weight")).unwrap();
        let b = st.f32(&format!("encoder.block.{name}.bias")).unwrap();
        correlate(x, &w, &b, stride, dilation, pad)
    };
    let snake = |x: &mut [Vec<f64>], name: &str| {
        let a = st.f32(&format!("encoder.block.{name}.alpha")).unwrap();
        for (row, alpha) in x.iter_mut().zip(a) {
            let a = f64::from(alpha);
            for v in row {
                *v += (a * *v).sin().powi(2) / (a + 1e-9);
            }
        }
    };
    let mut x = layer(&[samples], "0", 1, 1, 3);
    for (block, stride, pad) in [(1, 2, 1), (2, 4, 2), (3, 4, 2), (4, 5, 3), (5, 5, 3)] {
        for (unit, dilation) in [(0, 1), (1, 3), (2, 9)] {
            let name = format!("{block}.block.{unit}.block");
            let mut a = x.clone();
            snake(&mut a, &format!("{name}.0"));
            let mut b = layer(&a, &format!("{name}.1"), 1, dilation, 3 * dilation);
            snake(&mut b, &format!("{name}.2"));
            let delta = layer(&b, &format!("{name}.3"), 1, 1, 0);
            for (dst, src) in x.iter_mut().zip(delta) {
                add(dst, &src);
            }
        }
        snake(&mut x, &format!("{block}.block.3"));
        x = layer(&x, &format!("{block}.block.4"), stride, 1, pad);
    }
    snake(&mut x, "6");
    let last = layer(&x, "7", 1, 1, 1);
    (0..last[0].len())
        .map(|t| last.iter().map(|ch| ch[t]).collect())
        .collect()
}

// h3/kernels/audio_vae_kernels.cu:34-67. Pool V within each group of 8
// first, then take its expectation under the causal distribution.
fn attend(qkv: &[Vec<f64>], t: usize) -> Vec<f64> {
    let mut y = vec![0.; 32];
    for h in 0..8 {
        let base = h * 256;
        let q = &qkv[t][base..base + 256];
        let mut scores: Vec<f64> = qkv[..=t]
            .iter()
            .map(|row| {
                let k = &row[2048 + base..];
                q.iter().zip(k).map(|(a, b)| a * b).sum::<f64>() / 16.
            })
            .collect();
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for s in &mut scores {
            *s = (*s - max).exp();
        }
        let sum: f64 = scores.iter().sum();
        for (row, score) in qkv.iter().zip(scores) {
            let v = &row[4096 + base..4096 + base + 256];
            for (dst, group) in y.iter_mut().zip(v.as_chunks::<8>().0) {
                *dst += score / sum * group.iter().sum::<f64>() / 64.;
            }
        }
    }
    y
}

fn linear(x: &[f64], w: &[f32], b: &[f32]) -> Vec<f64> {
    assert_eq!(x.len() * b.len(), w.len());
    b.iter()
        .zip(w.chunks_exact(x.len()))
        .map(|(&bias, weights)| {
            x.iter()
                .zip(weights)
                .fold(f64::from(bias), |acc, (&v, &k)| acc + v * f64::from(k))
        })
        .collect()
}

fn head(st: &MappedSafeTensors, rows: Matrix) -> Matrix {
    let read = |key: &str| st.f32(key).unwrap();
    let norm = |x: &[f64], key: &str| {
        let w = read(&format!("pre_block.{key}.weight"));
        let b = read(&format!("pre_block.{key}.bias"));
        let mean = x.iter().sum::<f64>() / x.len() as f64;
        let variance = x.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / x.len() as f64;
        x.iter()
            .enumerate()
            .map(|(i, v)| (v - mean) / (variance + 1e-5).sqrt() * f64::from(w[i]) + f64::from(b[i]))
            .collect::<Vec<_>>()
    };
    let dense = |x: &[f64], key: &str| {
        linear(
            x,
            &read(&format!("{key}.weight")),
            &read(&format!("{key}.bias")),
        )
    };
    let w = read("pre_block.attn.qkv.weight");
    let b = [
        read("pre_block.attn.q_bias"),
        read("pre_block.attn.zero_k_bias"),
        read("pre_block.attn.v_bias"),
    ]
    .concat();
    let qkv: Matrix = rows
        .iter()
        .map(|row| linear(&norm(row, "norm1"), &w, &b))
        .collect();
    let mean = read("latents_mean");
    let std = read("latents_std");
    rows.iter()
        .enumerate()
        .map(|(t, row)| {
            let mut mixed = dense(&norm(row, "norm3"), "pre_block.proj");
            add(&mut mixed, &dense(&attend(&qkv, t), "pre_block.attn.proj"));
            let x = norm(&norm(&mixed, "norm2"), "mlp.norm");
            let mut gated = dense(&x, "pre_block.mlp.w1");
            for (v, g) in gated.iter_mut().zip(dense(&x, "pre_block.mlp.w0")) {
                let u = (2. / std::f64::consts::PI).sqrt() * (g + 0.044715 * g.powi(3));
                *v *= g * (1. + u.tanh()) / 2.;
            }
            add(&mut mixed, &dense(&gated, "pre_block.mlp.w2"));
            dense(&mixed, "mean_proj")
                .iter()
                .enumerate()
                .map(|(c, z)| (z - f64::from(mean[c])) / f64::from(std[c]))
                .collect()
        })
        .collect()
}

pub(super) fn stream(st: &MappedSafeTensors, pcm: &[f32], s: usize) -> Matrix {
    let input: Vec<_> = pcm.iter().skip(s).step_by(2).copied().collect();
    let samples = (0..input.len() / 800 * 800)
        .map(|t| {
            (t.saturating_sub(7)..=(t + 7).min(input.len() - 1))
                .map(|j| f64::from(input[j]) * f64::from(super::IMPULSE[t.abs_diff(j)]))
                .sum::<f64>() as f32 as f64
        })
        .collect();
    head(st, encoder(st, samples))
}

#[test]
fn reference_padding_and_causal_pool() {
    let x = [vec![1., 2., 3., 4., 5., 6., 7., 8., 9., 10.]];
    let w = [1., 2., 0., 0., 0., 0., 0., 0., 0., 3.];
    assert_eq!(correlate(&x, &w, &[1.], 5, 1, 3), [vec![22., 12.]]);
    let mut qkv = vec![vec![0.; 6144]; 3];
    for (t, row) in qkv.iter_mut().enumerate() {
        for (i, v) in row[4096..].iter_mut().enumerate() {
            *v = (t * 4 + i % 256) as f64;
        }
    }
    // Equal logits. Only the first two rows participate; mean time offset 2.
    assert_eq!(attend(&qkv, 0)[0], 3.5);
    assert_eq!(attend(&qkv, 1)[31], 253.5);
}
