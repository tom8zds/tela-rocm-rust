//! render-preview-gpu: the same pipeline as `tela-core`'s `render-preview`, but the DiT
//! blocks' int8 GEMMs run on the gfx1100 tensor cores.
//!
//! The GEMM is bit-exact against the CPU reference, so with identical inputs the two
//! binaries must produce byte-identical PNGs. That is the check this binary exists for.
//!
//!   set TELA_IMAGE_DIT=... ; set TELA_IMAGE_VAE=...
//!   cargo run --release --bin render-preview-gpu -- --size 128 --blocks 2 --out gpu.png

use std::path::PathBuf;
use std::time::Instant;

use tela_core::block::BlockWeights;
use tela_core::image_model::{image_forward, sample_image, ImageModelWeights};
use tela_core::linear_bf16::LinearBf16;
use tela_core::vae::{
    vae_decode, VaeDecoderWeights, VaeLayerWeights, VAE_DIM, VAE_PROJ, DEFAULT_LATENTS_MEAN,
    DEFAULT_LATENTS_STD,
};
use tela_core::MappedSafeTensors;
use tela_hip::{device_linear_shared, DeviceScratch, VramBudget};

fn arg(args: &[String], name: &str, default: usize) -> usize {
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

fn bf16_lin(st: &MappedSafeTensors, w: &str, b: &str, n: usize, k: usize) -> LinearBf16 {
    LinearBf16::new(st.f32_any(w).unwrap(), Some(st.f32_any(b).unwrap()), n, k)
}

fn load_dit_gpu(
    st: &MappedSafeTensors,
    n_blocks: usize,
    budget: &VramBudget,
) -> Result<ImageModelWeights, String> {
    let scratch = DeviceScratch::new();
    let mut blocks = Vec::new();
    let mut adaln = Vec::new();
    for i in 0..n_blocks {
        let p = format!("blocks.{i}.");
        let codes = |base: &str| st.i8(&format!("{base}.weight")).unwrap();
        let scale = |base: &str| st.f32(&format!("{base}.weight_scale")).unwrap();
        let block_bytes = 21504 * 5376 + 5376 * 7168 + 28672 * 5376 + 5376 * 14336;
        if !budget.can_fit(block_bytes) {
            return Err(format!(
                "VRAM budget: block {i} needs {:.0} MiB, available {:.0} MiB",
                block_bytes as f64 / 1048576.0,
                budget.available() as f64 / 1048576.0
            ));
        }
        blocks.push(BlockWeights {
            qkv: device_linear_shared(codes(&format!("{p}attn.qkv_proj")), scale(&format!("{p}attn.qkv_proj")), 21504, 5376, scratch.clone())?,
            out_proj: device_linear_shared(codes(&format!("{p}attn.out_proj")), scale(&format!("{p}attn.out_proj")), 5376, 7168, scratch.clone())?,
            fc1: device_linear_shared(codes(&format!("{p}mlp.fc1")), scale(&format!("{p}mlp.fc1")), 28672, 5376, scratch.clone())?,
            fc2: device_linear_shared(codes(&format!("{p}mlp.fc2")), scale(&format!("{p}mlp.fc2")), 5376, 14336, scratch.clone())?,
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
    Ok(ImageModelWeights {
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
    })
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
    let size = arg(&args, "--size", 128);
    let n_blocks = arg(&args, "--blocks", 2);
    let n_vae = arg(&args, "--vae-layers", 2);
    let text_len = arg(&args, "--text-len", 8);
    let out = str_arg(&args, "--out").unwrap_or_else(|| "preview_gpu.png".to_string());

    let dit = MappedSafeTensors::open(std::env::var("TELA_IMAGE_DIT")?)?;
    let vae = MappedSafeTensors::open(std::env::var("TELA_IMAGE_VAE")?)?;

    let budget = VramBudget::query(None).map_err(|e| format!("budget: {e}"))?;
    println!(
        "VRAM: total {:.0} MiB, reserve {:.0} MiB, available {:.0} MiB",
        budget.total as f64 / 1048576.0,
        budget.reserve as f64 / 1048576.0,
        budget.available() as f64 / 1048576.0
    );

    let t_load = Instant::now();
    let weights = load_dit_gpu(&dit, n_blocks, &budget)?;
    println!("uploaded {n_blocks} block(s) in {:?}", t_load.elapsed());

    let h_lat = size / 16;
    let w_lat = size / 16;
    // Project the stand-in text embeddings through condition_proj, as the refiner would.
    let raw_text = tela_core::noise::Noise::Uniform(0xC0FFEF).generate(text_len * 5120);
    let projection = bf16_lin(&dit, "condition_proj.weight", "condition_proj.bias", 5376, 5120);
    let text: Vec<f32> = projection.forward(&raw_text, text_len).iter().map(|&v| tela_core::to_bf16(v)).collect();

    let t0 = Instant::now();
    let x0 = sample_image(noise.generate(24 * h_lat * w_lat), |x, sigma, i| {
        image_forward(x, h_lat, w_lat, &text, text_len, sigma, i, &weights, n_blocks, 1e-5)
    });
    println!("sampling (GPU GEMM) done in {:?}", t0.elapsed());

    let vw = load_vae(&vae, n_vae);
    println!("X0SUM {:.9}", x0.iter().map(|v| *v as f64).sum::<f64>());
    let t1 = Instant::now();
    let img = vae_decode(&x0, h_lat, w_lat, &vw, n_vae, 1e-5);
    println!("vae done in {:?}", t1.elapsed());
    println!("IMGSUM {:.9}", img.iter().map(|v| *v as f64).sum::<f64>());

    let (h, w) = (h_lat * 16, w_lat * 16);
    let mut buf = vec![0u8; h * w * 3];
    for c in 0..3 {
        for i in 0..h * w {
            buf[i * 3 + c] = (img[c * h * w + i] * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    let f = std::fs::File::create(&out)?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(f), w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(&buf)?;
    println!("wrote {out} ({w}x{h})");
    let _ = PathBuf::from(&out);
    Ok(())
}
