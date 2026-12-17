//! Decode a dumped latent with the VAE, CPU or GPU.
//!
//!   set TELA_IMAGE_VAE=...
//!   cargo run --release --bin vae-decode -- <latent.bin> <out.png> <h_lat> [layers] [--gpu]
//!
//! The latent is channel-major `[24, h_lat, w_lat]` f32, as written by `tela-image
//! --dump-latent`.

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
    let latent_path = PathBuf::from(args.get(1).ok_or("latent path")?);
    let out_path = PathBuf::from(args.get(2).ok_or("output png")?);
    let h_lat: usize = args.get(3).and_then(|v| v.parse().ok()).ok_or("h_lat")?;
    let layers: Option<usize> = args.get(4).and_then(|v| v.parse().ok());
    let gpu = args.iter().any(|a| a == "--gpu");
    let px_path = args
        .iter()
        .position(|a| a == "--px")
        .and_then(|i| args.get(i + 1))
        .map(PathBuf::from);
    let stage_path = args
        .iter()
        .position(|a| a == "--stages")
        .and_then(|i| args.get(i + 1))
        .map(PathBuf::from);

    let vae = MappedSafeTensors::open(PathBuf::from(std::env::var("TELA_IMAGE_VAE")?))?;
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

    let bytes = std::fs::read(&latent_path)?;
    let latent: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(latent.len(), 24 * h_lat * h_lat, "latent size");
    let n = layers.unwrap_or(n_layers);

    let t = Instant::now();
    let mut px_out: Vec<f32> = Vec::new();
    let mut stage_out: Vec<Vec<f32>> = Vec::new();
    let img = if gpu {
        let gv = GpuVae::upload(&vw)?;
        let up = t.elapsed();
        let (img, px) = if stage_path.is_some() {
            let (st, px, img) = gv.decode_stages(&latent, h_lat, h_lat, n, 1e-5)?;
            stage_out = st;
            (img, px)
        } else if px_path.is_some() {
            let (px, img) = gv.decode_px(&latent, h_lat, h_lat, n, 1e-5)?;
            (img, px)
        } else {
            (gv.decode(&latent, h_lat, h_lat, n, 1e-5)?, Vec::new())
        };
        px_out = px;
        println!("gpu vae ({n} layers) in {:?} (weights {:?})", t.elapsed(), up);
        img
    } else {
        let img = vae_decode(&latent, h_lat, h_lat, &vw, n, 1e-5);
        println!("cpu vae ({n} layers) in {:?}", t.elapsed());
        img
    };

    if let Some(dir) = stage_path {
        std::fs::create_dir_all(&dir)?;
        for (i, st) in stage_out.iter().enumerate() {
            let mut bytes = Vec::with_capacity(st.len() * 4);
            for v in st {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(dir.join(format!("stage{i}.bin")), bytes)?;
        }
        println!("wrote {} stages", stage_out.len());
    }

    if let Some(path) = px_path {
        let n_px = h_lat * h_lat;
        assert_eq!(px_out.len(), n_px * VAE_PROJ, "px export needs the gpu path");
        let mut bytes = Vec::with_capacity(px_out.len() * 4);
        for v in &px_out {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&path, bytes)?;
        println!("wrote {} ({} floats)", path.display(), px_out.len());
    }

    let (h, w) = (h_lat * 16, h_lat * 16);
    let mut buf = vec![0u8; h * w * 3];
    for c in 0..3 {
        for i in 0..h * w {
            buf[i * 3 + c] = (img[c * h * w + i] * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    let f = std::fs::File::create(&out_path)?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(f), w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(&buf)?;
    println!("wrote {}", out_path.display());
    Ok(())
}
