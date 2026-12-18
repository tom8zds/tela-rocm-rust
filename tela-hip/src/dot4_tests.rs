//! Native gfx1030 checks. Inputs include both signed endpoints and unaligned row strides.
use super::*;

fn data(len: usize, mut seed: u32) -> Vec<i8> {
    (0..len)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as i8
        })
        .collect()
}

fn dot(a: &[i8], b: &[i8]) -> i32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| i32::from(x) * i32::from(y))
        .sum()
}

#[test]
fn image_dispatch() {
    let kernels = dev_block::DitKernels::for_image();
    assert_eq!(kernels.gemm, GemmKernel::Dot4);
    assert!(!kernels.fused_projection);
    assert_eq!(kernels.attention, dev_block::Attention::Bf16);
    assert_eq!(kernels.gemm.projection_rows(65), 65);
}

#[test]
fn explicit_wmma_diagnostics_fail_before_hip() {
    for kernel in [
        GemmKernel::Wmma,
        GemmKernel::Lds,
        GemmKernel::Register,
        GemmKernel::Pipeline,
    ] {
        let error = kernel.check_supported().unwrap_err();
        assert!(error.contains("WMMA") && error.contains("gfx1030"));
        assert_eq!(
            convrot_gemm_i8_with(&[], &[], 1, 1, 1, kernel),
            Err(error.clone())
        );
        assert_eq!(
            bench_convrot_gemm_i8(&[], &[], 1, 1, 1, kernel, 1),
            Err(error)
        );
    }
    assert!(GemmKernel::Dot4.check_supported().is_ok());
    assert!(GemmKernel::Naive.check_supported().is_ok());
}

#[test]
#[ignore = "requires gfx1030"]
fn signed_tiles() -> Result<(), String> {
    select_device(0)?;
    for (m, n, k) in [
        (1, 1, 1),
        (2, 3, 2),
        (8, 15, 3),
        (8, 19, 68),
        (9, 17, 4),
        (63, 65, 31),
        (64, 64, 32),
        (65, 63, 33),
        (76, 131, 127),
        (128, 128, 512),
        (17, 65, 5376),
        (2060, 9, 64),
    ] {
        let q = data(m * k, 0xad12);
        let b = data(n * k, 0x17ab);
        let got = convrot_gemm_i8_with(&q, &b, m, n, k, GemmKernel::Dot4)?;
        for (i, a) in q.chunks_exact(k).enumerate() {
            for (j, w) in b.chunks_exact(k).enumerate() {
                assert_eq!(got[i * n + j], dot(a, w), "{m}x{n}x{k} at {i},{j}");
            }
        }
        let weights = GpuConvRotWeights::upload(&b, vec![1.; n], n, k)?;
        assert_eq!(gemm_i8(&weights, &q, m)?, got, "dispatch {m}x{n}x{k}");
        eprintln!("{m}x{n}x{k} exact CPU and model dispatch");
    }
    let q = vec![i8::MIN; 131072];
    let run = |k| convrot_gemm_i8_with(&q[..k], &q[..k], 1, 1, k, GemmKernel::Dot4);
    assert_eq!(run(131071)?, [131071 * 16384]);
    assert!(run(131072).is_err());
    for kernel in [
        GemmKernel::Wmma,
        GemmKernel::Lds,
        GemmKernel::Register,
        GemmKernel::Pipeline,
    ] {
        assert!(convrot_gemm_i8_with(&q[..16], &q[..16], 1, 1, 16, kernel).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires gfx1030"]
fn w4a8_f32_to_int32() -> Result<(), String> {
    select_device(0)?;
    let (n, k, group) = (67, 256, 16);
    let codebook = (0..16).map(|v| (v - 8) as f32).collect::<Vec<_>>();
    use tela_core::convrot::{hadamard256_cached, quantize_rows, rotate_activations};
    let mut weights = GpuConvRotWeights::from_w4a8(
        &data(n * k / 2, 123),
        &codebook,
        &vec![1.; n],
        &vec![0x38; n * k / group],
        n,
        k,
        group,
        DeviceScratch::new(),
    )?;
    let mut codes = vec![0i8; n * k];
    weights.codes_buf().download(&mut codes)?;
    // H3 W4A8 keeps the ConvRot basis. Test the separate plain FP32 input path too.
    assert!(!weights.plain);
    for plain in [false, true] {
        weights.plain = plain;
        for m in [1, 8, 9, 65] {
            let input: Vec<_> = (0..m * k)
                .map(|i| ((i * 137) % 255) as f32 - 127.)
                .collect();
            let (got, scales) = weights.fused_forward(&input, m)?;
            let (q, expected) = if plain {
                (input.iter().map(|x| *x as i8).collect(), vec![1.; m])
            } else {
                let rot = rotate_activations(&input, m, k, hadamard256_cached()).unwrap();
                quantize_rows(&rot, m, k)
            };
            assert_eq!(scales, expected);
            for (i, a) in q.chunks_exact(k).enumerate() {
                for (j, b) in codes.chunks_exact(k).enumerate() {
                    assert_eq!(got[i * n + j], dot(a, b), "plain={plain}, m={m}, {i},{j}");
                }
            }
        }
    }
    Ok(())
}
