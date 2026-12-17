//! render-preview: noise -> PDD sampling -> image VAE -> PNG.
//!
//! This is the end-to-end plumbing check. It runs the real checkpoints through the real
//! code path, but takes **random text embeddings** (the Qwen3-VL encoder is not ported yet)
//! and can run only a prefix of the 50 blocks, so the picture is not a prompt render.
//!
//!   set TELA_IMAGE_DIT=...\minimax_h3_image_pruned_int8_convrot.safetensors
//!   set TELA_IMAGE_VAE=...\minimax_h3_image_vae_fp16.safetensors
//!   cargo run --release --bin render-preview -- --size 128 --blocks 2 --out preview.png

use std::path::PathBuf;

use tela_core::block::BlockWeights;
use tela_core::convrot::ConvRotInt8Linear;
use tela_core::image_model::{image_forward, sample_image, ImageModelWeights};
use tela_core::linear_bf16::LinearBf16;
use tela_core::vae::{
    vae_decode, VaeDecoderWeights, VaeLayerWeights, VAE_DIM, VAE_PROJ, DEFAULT_LATENTS_MEAN,
    DEFAULT_LATENTS_STD,
};
use tela_core::MappedSafeTensors;

fn parse_arg(args: &[String], name: &str, default: usize) -> usize {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn str_arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn convrot(st: &MappedSafeTensors, base: &str, n: usize, k: usize) -> ConvRotInt8Linear {
    ConvRotInt8Linear::new(
        st.i8(&format!("{base}.weight")).unwrap().to_vec(),
        st.f32(&format!("{base}.weight_scale")).unwrap(),
        None,
        n,
        k,
    )
}

fn bf16_lin(st: &MappedSafeTensors, w: &str, b: &str, n: usize, k: usize) -> LinearBf16 {
    LinearBf16::new(st.f32_any(w).unwrap(), Some(st.f32_any(b).unwrap()), n, k)
}

fn load_dit(st: &MappedSafeTensors, n_blocks: usize) -> ImageModelWeights {
    let mut blocks = Vec::new();
    let mut adaln = Vec::new();
    for i in 0..n_blocks {
        let p = format!("blocks.{i}.");
        blocks.push(BlockWeights {
            qkv: convrot(st, &format!("{p}attn.qkv_proj"), 21504, 5376),
            out_proj: convrot(st, &format!("{p}attn.out_proj"), 5376, 7168),
            fc1: convrot(st, &format!("{p}mlp.fc1"), 28672, 5376),
            fc2: convrot(st, &format!("{p}mlp.fc2"), 5376, 14336),
            norm1: st.f32_any(&format!("{p}norm1.weight")).unwrap(),
            norm2: st.f32_any(&format!("{p}norm2.weight")).unwrap(),
            q_norm: st.f32_any(&format!("{p}attn.q_norm.weight")).unwrap(),
            k_norm: st.f32_any(&format!("{p}attn.k_norm.weight")).unwrap(),
        });
        adaln.push((
            st.f32_any(&format!("{p}adaln_proj.linear.weight")).unwrap(),
            st.f32_any(&format!("{p}adaln_proj.linear.bias")).unwrap(),
        ));
    }
    ImageModelWeights {
        video_patch_proj: bf16_lin(st, "video_patch_proj.weight", "video_patch_proj.bias", 5376, 96),
        blocks,
        block_adaln: adaln,
        final_norm: st.f32_any("final_layer.norm.weight").unwrap(),
        final_adaln_w: st.f32_any("final_layer.adaln_proj.linear.weight").unwrap(),
        final_adaln_b: st.f32_any("final_layer.adaln_proj.linear.bias").unwrap(),
        video_out_w: st.f32_any("final_layer.video_out.weight").unwrap(),
        video_out_b: st.f32_any("final_layer.video_out.bias").unwrap(),
        curve_table: st.f32_any("adaln_t_table").unwrap(),
        inv_freq: st.f32_any("rope.inv_freq").unwrap(),
    }
}

fn load_vae(st: &MappedSafeTensors, n_layers: usize) -> VaeDecoderWeights {
    let d = "decoder.";
    let mut layers = Vec::new();
    for i in 0..n_layers {
        let p = format!("{d}transformer_blocks.{i}.");
        layers.push(VaeLayerWeights {
            qkv: bf16_lin(st, &format!("{p}attn.to_qkv.weight"), &format!("{p}attn.to_qkv.bias"), 3 * VAE_DIM, VAE_DIM),
            out_proj: bf16_lin(st, &format!("{p}attn.to_out.weight"), &format!("{p}attn.to_out.bias"), VAE_DIM, VAE_DIM),
            w1: bf16_lin(st, &format!("{p}ff.w1.weight"), &format!("{p}ff.w1.bias"), 8192, VAE_DIM),
            w2: bf16_lin(st, &format!("{p}ff.w2.weight"), &format!("{p}ff.w2.bias"), VAE_DIM, 4096),
            norm1: st.f32_any(&format!("{p}norm1.weight")).unwrap(),
            norm2: st.f32_any(&format!("{p}norm2.weight")).unwrap(),
            scale1: None,
            scale2: None,
        });
    }
    VaeDecoderWeights {
        post_quant: LinearBf16::new(
            st.f32_any("post_quant_conv.weight").unwrap(),
            Some(st.f32_any("post_quant_conv.bias").unwrap()),
            24,
            24,
        ),
        x_embed: bf16_lin(st, &format!("{d}x_embedder.weight"), &format!("{d}x_embedder.bias"), VAE_DIM, 24),
        reg_tokens: st.f32_any(&format!("{d}register_tokens")).unwrap(),
        mask_token: st.f32_any(&format!("{d}mask_token")).unwrap(),
        layers,
        norm_out_w: st.f32_any(&format!("{d}norm_out.weight")).unwrap(),
        norm_out_b: st.f32_any(&format!("{d}norm_out.bias")).unwrap(),
        proj_out: bf16_lin(st, &format!("{d}proj_out.weight"), &format!("{d}proj_out.bias"), VAE_PROJ, VAE_DIM),
        latents_mean: DEFAULT_LATENTS_MEAN.to_vec(),
        latents_std: DEFAULT_LATENTS_STD.to_vec(),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let noise = tela_core::noise::Noise::from_args(&args)?;
    println!("{noise}");
    let size = parse_arg(&args, "--size", 128);
    let n_blocks = parse_arg(&args, "--blocks", 2);
    let n_vae_layers = parse_arg(&args, "--vae-layers", 2);
    let text_len = parse_arg(&args, "--text-len", 8);
    let out = str_arg(&args, "--out").unwrap_or_else(|| "preview.png".to_string());

    let dit_path = std::env::var("TELA_IMAGE_DIT")?;
    let vae_path = std::env::var("TELA_IMAGE_VAE")?;
    let dit = MappedSafeTensors::open(PathBuf::from(&dit_path))?;
    let vae = MappedSafeTensors::open(PathBuf::from(&vae_path))?;

    let h_lat = size / 16;
    let w_lat = size / 16;
    let n_lat = 24 * h_lat * w_lat;
    println!(
        "size={size} latent={h_lat}x{w_lat} blocked={n_blocks}/50 vae_layers={n_vae_layers}/32 text_len={text_len}"
    );

    let weights = load_dit(&dit, n_blocks);
    // Random text embeddings stand in for the Qwen3-VL encoder.
    // Project the stand-in text embeddings through condition_proj, as the refiner would.
    let raw_text = tela_core::noise::Noise::Uniform(0xC0FFEF).generate(text_len * 5120);
    let projection = bf16_lin(&dit, "condition_proj.weight", "condition_proj.bias", 5376, 5120);
    let text: Vec<f32> = projection.forward(&raw_text, text_len).iter().map(|&v| tela_core::to_bf16(v)).collect();

    let t0 = std::time::Instant::now();
    let x0 = sample_image(noise.generate(n_lat), |x, sigma, i| {
        println!("  step {i}: sigma={sigma:.4}");
        image_forward(x, h_lat, w_lat, &text, text_len, sigma, i, &weights, n_blocks, 1e-5)
    });
    println!("sampling done in {:?}", t0.elapsed());

    let vw = load_vae(&vae, n_vae_layers);
    println!("X0SUM {:.9}", x0.iter().map(|v| *v as f64).sum::<f64>());
    let t1 = std::time::Instant::now();
    let img = vae_decode(&x0, h_lat, w_lat, &vw, n_vae_layers, 1e-5);
    println!("vae done in {:?}", t1.elapsed());
    println!("IMGSUM {:.9}", img.iter().map(|v| *v as f64).sum::<f64>());

    let (h, w) = (h_lat * 16, w_lat * 16);
    let mut u8buf = vec![0u8; h * w * 3];
    for c in 0..3 {
        for i in 0..h * w {
            u8buf[i * 3 + c] = (img[c * h * w + i] * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    let file = std::fs::File::create(&out)?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(&u8buf)?;
    println!("wrote {out} ({w}x{h})");
    Ok(())
}
