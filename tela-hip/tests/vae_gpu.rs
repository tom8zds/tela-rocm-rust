//! GPU VAE tests.
//!
//! The CPU parity tests load the real checkpoint (`TELA_IMAGE_VAE`) and are opt-in because
//! they touch the GPU: set `TELA_GPU=1` (and the checkpoint env var) to run them. Without it
//! they skip, so a plain `cargo nextest run` on a machine where the driver is in use stays
//! harmless. nextest runs every test in its own process, so a bad kernel cannot take the
//! other tests down with it.
//!
//!   TELA_GPU=1 TELA_IMAGE_VAE=... cargo nextest run --test vae-gpu
//!
//! The tests are deliberately layered: zero layers isolates x_embed + head, one layer adds
//! the attention/MLP block, and the full run is the end-to-end parity check.

use std::path::PathBuf;

use tela_core::linear_bf16::LinearBf16;
use tela_core::vae::{
    vae_decode, VaeDecoderWeights, VaeLayerWeights, VAE_DIM, VAE_PROJ, DEFAULT_LATENTS_MEAN,
    DEFAULT_LATENTS_STD,
};
use tela_core::MappedSafeTensors;
use tela_hip::vae_gpu::{f16_bits, GpuVae};

// ---- fp16 conversion (pure host logic, always runs) -----------------------------------

fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let mant = (bits & 0x3ff) as f32;
    match exp {
        0 => sign * mant * 2f32.powi(-24),
        31 => {
            if mant == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + mant / 1024.0) * 2f32.powi(exp - 15),
    }
}

#[test]
fn f16_conversion_matches_known_values() {
    for v in [0.0f32, 1.0, -1.0, 0.5, 2.0, 65504.0, -65504.0, 6.1035156e-5] {
        let back = f16_to_f32(f16_bits(v));
        assert_eq!(back, v, "roundtrip {v}");
    }
    assert_eq!(f16_bits(0.0), 0x0000);
    assert_eq!(f16_bits(1.0), 0x3c00);
    assert_eq!(f16_bits(-2.0), 0xc000);
    // Values that came from the fp16 checkpoint must round-trip exactly.
    for bits in [0x3c01u16, 0x1234, 0x7bff, 0x8001] {
        assert_eq!(f16_bits(f16_to_f32(bits)), bits, "bits {bits:#06x}");
    }
}

// ---- checkpoint loading ---------------------------------------------------------------

fn bf16_lin(st: &MappedSafeTensors, w: &str, b: &str, n: usize, k: usize) -> LinearBf16 {
    LinearBf16::new(st.f32_any(w).unwrap(), Some(st.f32_any(b).unwrap()), n, k)
}

fn load(n_layers: usize) -> Option<VaeDecoderWeights> {
    if std::env::var("TELA_GPU").is_err() {
        return None;
    }
    let path = std::env::var("TELA_IMAGE_VAE").ok()?;
    let st = MappedSafeTensors::open(PathBuf::from(path)).unwrap();
    let d = "decoder.";
    let mut layers = Vec::new();
    for i in 0..n_layers {
        let p = format!("{d}transformer_blocks.{i}.");
        layers.push(VaeLayerWeights {
            qkv: bf16_lin(&st, &format!("{p}attn.to_qkv.weight"), &format!("{p}attn.to_qkv.bias"), 3 * VAE_DIM, VAE_DIM),
            out_proj: bf16_lin(&st, &format!("{p}attn.to_out.weight"), &format!("{p}attn.to_out.bias"), VAE_DIM, VAE_DIM),
            w1: bf16_lin(&st, &format!("{p}ff.w1.weight"), &format!("{p}ff.w1.bias"), 8192, VAE_DIM),
            w2: bf16_lin(&st, &format!("{p}ff.w2.weight"), &format!("{p}ff.w2.bias"), VAE_DIM, 4096),
            norm1: st.f32_any(&format!("{p}norm1.weight")).unwrap(),
            norm2: st.f32_any(&format!("{p}norm2.weight")).unwrap(),
            scale1: Some(st.f32_any(&format!("{p}scale1")).unwrap()),
            scale2: Some(st.f32_any(&format!("{p}scale2")).unwrap()),
        });
    }
    Some(VaeDecoderWeights {
        post_quant: LinearBf16::new(
            st.f32_any("post_quant_conv.weight").unwrap(),
            Some(st.f32_any("post_quant_conv.bias").unwrap()),
            24,
            24,
        ),
        x_embed: bf16_lin(&st, &format!("{d}x_embedder.weight"), &format!("{d}x_embedder.bias"), VAE_DIM, 24),
        reg_tokens: st.f32_any(&format!("{d}register_tokens")).unwrap(),
        mask_token: st.f32_any(&format!("{d}mask_token")).unwrap(),
        layers,
        norm_out_w: st.f32_any(&format!("{d}norm_out.weight")).unwrap(),
        norm_out_b: st.f32_any(&format!("{d}norm_out.bias")).unwrap(),
        proj_out: bf16_lin(&st, &format!("{d}proj_out.weight"), &format!("{d}proj_out.bias"), VAE_PROJ, VAE_DIM),
        latents_mean: DEFAULT_LATENTS_MEAN.to_vec(),
        latents_std: DEFAULT_LATENTS_STD.to_vec(),
    })
}

fn latent(h_lat: usize) -> Vec<f32> {
    let n = h_lat * h_lat;
    let mut s = 0x1234_5678u32;
    (0..24 * n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32 - 0.5) * 2.0
        })
        .collect()
}

fn check_against_cpu(w: &VaeDecoderWeights, h_lat: usize, n_layers: usize, rel: f64, max_abs: f32) {
    let z = latent(h_lat);
    let gv = GpuVae::upload(w).unwrap();
    let gpu = gv.decode(&z, h_lat, h_lat, n_layers, 1e-5).unwrap();
    let cpu = vae_decode(&z, h_lat, h_lat, w, n_layers, 1e-5);
    assert_eq!(gpu.len(), cpu.len());

    let mut max = 0.0f32;
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&a, &b) in gpu.iter().zip(cpu.iter()) {
        max = max.max((a - b).abs());
        num += (a as f64 - b as f64).powi(2);
        den += (b as f64).powi(2);
    }
    let rel_l2 = (num / den.max(1e-30)).sqrt();
    println!("layers={n_layers} h={h_lat}: rel_l2={rel_l2:.3e} max_abs={max:.6}");
    assert!(rel_l2 < rel, "rel_l2 {rel_l2:.3e} >= {rel:.3e}");
    assert!(max < max_abs, "max_abs {max:.6} >= {max_abs:.6}");
}

#[test]
fn gpu_vae_zero_layers_matches_cpu() {
    let Some(w) = load(0) else { return };
    check_against_cpu(&w, 8, 0, 1e-3, 2e-3);
}

#[test]
fn gpu_vae_one_layer_matches_cpu() {
    let Some(w) = load(1) else { return };
    check_against_cpu(&w, 8, 1, 3e-3, 5e-3);
}

#[test]
fn gpu_vae_full_matches_cpu() {
    let Some(w) = load(24) else { return };
    check_against_cpu(&w, 8, 24, 1e-2, 2e-2);
}

#[test]
fn gpu_gemm_matches_cpu() {
    if std::env::var("TELA_GPU").is_err() {
        return;
    }
    for (m, n, k) in [(16usize, 32usize, 16usize), (17, 37, 53), (64, 1024, 32), (69, 3072, 1024)] {
        let (gpu, cpu) = tela_hip::vae_gpu::gemm_probe(m, n, k, 7).unwrap();
        let mut max = 0.0f32;
        let mut rel = 0.0f64;
        let mut den = 0.0f64;
        for (&a, &b) in gpu.iter().zip(cpu.iter()) {
            max = max.max((a - b).abs());
            rel += (a as f64 - b as f64).powi(2);
            den += (b as f64).powi(2);
        }
        let rel = (rel / den.max(1e-30)).sqrt();
        println!("gemm {m}x{n}x{k}: rel_l2={rel:.3e} max_abs={max:.6}");
        assert!(rel < 1e-5, "{m}x{n}x{k} rel {rel:.3e}");
        assert!(max < 1e-4, "{m}x{n}x{k} max {max:.6}");
    }
}
