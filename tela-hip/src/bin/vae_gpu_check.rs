//! Compare the GPU VAE decoder against the CPU reference.
//!
//!   set TELA_IMAGE_VAE=... ; cargo run --release --bin vae-gpu-check -- [h_lat] [layers] [--gpu-only]
//!
//! Defaults: h_lat=w_lat=8 (128px), all layers. The CPU run is only for the parity check;
//! `--gpu-only` times the GPU path alone.

use std::path::PathBuf;
use std::time::Instant;

use tela_core::linear_bf16::LinearBf16;
use tela_core::vae::{
    vae_decode, VaeDecoderWeights, VaeLayerWeights, VAE_DIM, VAE_PROJ, DEFAULT_LATENTS_MEAN,
    DEFAULT_LATENTS_STD,
};
use tela_core::MappedSafeTensors;
use tela_hip::vae_gpu::GpuVae;

fn bf16_lin(st: &MappedSafeTensors, w: &str, b: &str, n: usize, k: usize) -> LinearBf16 {
    LinearBf16::new(st.f32_any(w).unwrap(), Some(st.f32_any(b).unwrap()), n, k)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let h_lat: usize = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(8);
    let layers: Option<usize> = args.get(2).and_then(|v| v.parse().ok());
    let gpu_only = args.iter().any(|a| a == "--gpu-only");

    let path = std::env::var("TELA_IMAGE_VAE")?;
    let vae = MappedSafeTensors::open(PathBuf::from(path))?;
    let d = "decoder.";
    let mut n_layers = 0usize;
    while vae
        .meta(&format!("{d}transformer_blocks.{n_layers}.attn.to_qkv.weight"))
        .is_ok()
    {
        n_layers += 1;
    }
    let mut ls = Vec::new();
    for i in 0..n_layers {
        let p = format!("{d}transformer_blocks.{i}.");
        ls.push(VaeLayerWeights {
            qkv: bf16_lin(&vae, &format!("{p}attn.to_qkv.weight"), &format!("{p}attn.to_qkv.bias"), 3 * VAE_DIM, VAE_DIM),
            out_proj: bf16_lin(&vae, &format!("{p}attn.to_out.weight"), &format!("{p}attn.to_out.bias"), VAE_DIM, VAE_DIM),
            w1: bf16_lin(&vae, &format!("{p}ff.w1.weight"), &format!("{p}ff.w1.bias"), 8192, VAE_DIM),
            w2: bf16_lin(&vae, &format!("{p}ff.w2.weight"), &format!("{p}ff.w2.bias"), VAE_DIM, 4096),
            norm1: vae.f32_any(&format!("{p}norm1.weight"))?,
            norm2: vae.f32_any(&format!("{p}norm2.weight"))?,
            scale1: Some(vae.f32_any(&format!("{p}scale1"))?),
            scale2: Some(vae.f32_any(&format!("{p}scale2"))?),
        });
    }
    let vw = VaeDecoderWeights {
        post_quant: LinearBf16::new(
            vae.f32_any("post_quant_conv.weight")?,
            Some(vae.f32_any("post_quant_conv.bias")?),
            24,
            24,
        ),
        x_embed: bf16_lin(&vae, &format!("{d}x_embedder.weight"), &format!("{d}x_embedder.bias"), VAE_DIM, 24),
        reg_tokens: vae.f32_any(&format!("{d}register_tokens"))?,
        mask_token: vae.f32_any(&format!("{d}mask_token"))?,
        layers: ls,
        norm_out_w: vae.f32_any(&format!("{d}norm_out.weight"))?,
        norm_out_b: vae.f32_any(&format!("{d}norm_out.bias"))?,
        proj_out: bf16_lin(&vae, &format!("{d}proj_out.weight"), &format!("{d}proj_out.bias"), VAE_PROJ, VAE_DIM),
        latents_mean: DEFAULT_LATENTS_MEAN.to_vec(),
        latents_std: DEFAULT_LATENTS_STD.to_vec(),
    };

    let n = h_lat * h_lat;
    let mut s = 0x1234_5678u32;
    let latent: Vec<f32> = (0..24 * n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32 - 0.5) * 2.0
        })
        .collect();

    let use_layers = layers.unwrap_or(vw.layers.len());

    let t0 = Instant::now();
    let gv = GpuVae::upload(&vw)?;
    println!("vae weights on device in {:?}", t0.elapsed());

    let t1 = Instant::now();
    let gpu = gv.decode(&latent, h_lat, h_lat, use_layers, 1e-5)?;
    let gpu_t = t1.elapsed();
    println!("gpu vae ({use_layers} layers, {h_lat}x{h_lat} latent) in {gpu_t:?}");

    if gpu_only {
        return Ok(());
    }

    let t2 = Instant::now();
    let cpu = vae_decode(&latent, h_lat, h_lat, &vw, use_layers, 1e-5);
    println!("cpu vae ({use_layers} layers) in {:?}", t2.elapsed());

    let mut max = 0.0f32;
    let mut sum = 0.0f64;
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&a, &b) in gpu.iter().zip(cpu.iter()) {
        let d = (a - b).abs();
        max = max.max(d);
        sum += d as f64;
        num += (a as f64 - b as f64).powi(2);
        den += (b as f64).powi(2);
    }
    println!(
        "gpu vs cpu: max_abs={max:.6} mean_abs={:.6} rel_l2={:.3e}",
        sum / gpu.len() as f64,
        (num / den.max(1e-30)).sqrt()
    );
    Ok(())
}
