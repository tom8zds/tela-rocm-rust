//! Small-`m` GEMMs: the text tower (int8 ConvRot) and the refiner (f16) multiply a handful
//! of prompt rows by very wide weights, so both use the dedicated memory-bound kernel.

use tela_core::linear_bf16::LinearBf16;
use tela_hip::bf16_gpu::Bf16LinearGpu;
use tela_hip::{gemm_i8, GpuConvRotWeights};

fn lcg(seed: u32) -> impl FnMut() -> u32 {
    let mut s = seed;
    move || {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        s
    }
}

#[test]
fn int8_small_m_matches_exact_integer_dot() {
    let mut rnd = lcg(7);
    let (n, k) = (300usize, 512usize);
    let codes: Vec<i8> = (0..n * k).map(|_| (rnd() % 255) as i32 as i8 - 127).collect();
    let scale: Vec<f32> = (0..n).map(|_| 0.001 * (1 + rnd() % 7) as f32).collect();
    let w = GpuConvRotWeights::upload(&codes, scale, n, k).unwrap();

    for m in [1usize, 2, 5] {
        let q: Vec<i8> = (0..m * k).map(|_| (rnd() % 255) as i32 as i8 - 127).collect();
        let got = gemm_i8(&w, &q, m).unwrap();
        for i in 0..m {
            for j in 0..n {
                let want: i32 = (0..k)
                    .map(|t| q[i * k + t] as i32 * codes[j * k + t] as i32)
                    .sum();
                assert_eq!(got[i * n + j], want, "m={m} at [{i},{j}]");
            }
        }
    }
}

#[test]
fn f16_small_m_matches_f32_reference() {
    let mut rnd = lcg(11);
    let (n, k) = (256usize, 640usize);
    let w: Vec<f32> = (0..n * k).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
    let bias: Vec<f32> = (0..n).map(|_| (rnd() % 101) as f32 / 100.0 - 0.5).collect();

    // The checkpoint stores bf16; build the same bytes the model loader hands over.
    let bf16_bytes: Vec<u8> = w
        .iter()
        .flat_map(|&v| {
            let bits = v.to_bits();
            let rounded = if bits & 0x7fff != 0 || bits & 0x7f80_0000 != 0 {
                ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
            } else {
                (bits >> 16) as u16
            };
            rounded.to_le_bytes()
        })
        .collect();
    // The device converts bf16 -> f16 directly; the reference has to do the same.
    let stored: Vec<f32> = bf16_bytes
        .chunks(2)
        .map(|c| {
            let b = u16::from_le_bytes([c[0], c[1]]);
            let v = tela_core::safetensors::bf16_to_f32(b);
            tela_hip::vae_gpu::f16_to_f32(tela_hip::vae_gpu::f16_bits(v))
        })
        .collect();
    let backend = Bf16LinearGpu::from_bf16_bytes(&bf16_bytes, n, k, Some(&bias)).unwrap();
    let lin = LinearBf16::with_backend(std::sync::Arc::new(backend), Some(bias.clone()), n, k);

    for m in [1usize, 2, 5, 8] {
        let x: Vec<f32> = (0..m * k).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
        let got = lin.forward(&x, m);
        let mut worst = 0.0f32;
        for i in 0..m {
            for j in 0..n {
                let mut want = bias[j];
                let mut l1 = 0.0f32;
                for t in 0..k {
                    let xr = tela_hip::vae_gpu::f16_to_f32(tela_hip::vae_gpu::f16_bits(x[i * k + t]));
                    let term = xr * stored[j * k + t];
                    want += term;
                    l1 += term.abs();
                }
                let err = (got[i * n + j] - want).abs();
                let tol = 1e-4 + 1e-4 * l1;
                worst = worst.max(err / tol);
                assert!(err <= tol, "m={m} at [{i},{j}]: {} vs {want}", got[i * n + j]);
            }
        }
        println!("m={m} worst excess {worst:.3}");
    }
}
