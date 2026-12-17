//! Image VAE decoder (single tile), following `models/h3/image_vae.cpp`.
//!
//! ```text
//! z    = latent * latents_std + latents_mean         # 24 channels
//! tok  = x_embedder(post_quant_conv(z))              # 24 -> 1024, one token per latent cell
//! seq  = [tok ... | 4 register tokens | 1 mask token]
//! for 32 layers:
//!     x += out( attend( qkv( rmsnorm(x, norm1) ) ) )   * scale1
//!     x += w2( swiglu( w1( rmsnorm(x, norm2) ) ) )     * scale2
//! px   = proj_out( layernorm(x[0..num_patches], norm_out) )   # [N, 3*16*16]
//! img  = unpatchify(px) 鈫?[3, 16*h_lat, 16*w_lat]
//! ```
//!
//! Facts that are easy to get wrong, all taken from the source:
//!   * RoPE is 2-D over normalised coordinates `2*((i+0.5)/n) - 1`, 8 frequencies per axis,
//!     `theta = 100`, applied as split-half pairs (dim p against p+16); suffix tokens get
//!     `(1, 0)` (no rotation);
//!   * attention covers the whole sequence (one segment per tile) and is not causal;
//!   * `norm_out` is a real LayerNorm (mean-centred, with bias), unlike the block norms.

use crate::linear_bf16::LinearBf16;
use crate::norm::to_bf16;

pub const VAE_DIM: usize = 1024;
pub const VAE_HEADS: usize = 16;
pub const VAE_HEAD_DIM: usize = 64;
pub const VAE_PATCH: usize = 16;
pub const VAE_PROJ: usize = 768;
pub const VAE_REG: usize = 4;
pub const VAE_SUFFIX: usize = VAE_REG + 1;
pub const VAE_ROPE_PAIRS: usize = 16;
pub const VAE_LATENT_CHANNELS: usize = 24;
pub const VAE_EPS: f32 = 1e-5;
pub const VAE_THETA: f32 = 100.0;

/// Default latent de-normalisation constants (used when the checkpoint has none).
pub const DEFAULT_LATENTS_MEAN: [f32; 24] = [
    0.85809034, -0.96065915, 1.066164, -0.50903255, -0.27275819, -1.3675414, -0.2553255,
    -0.26907554, -0.5376841, -0.04640973, 0.66573703, 0.19690128, -0.5460608, -0.4035342,
    -0.23683025, 0.25928453, -0.30133945, 0.21134199, -1.1206849, 0.35819334, -0.04225144,
    0.260483, 0.22864093, 0.7056032,
];
pub const DEFAULT_LATENTS_STD: [f32; 24] = [
    1.2223774, 1.2767264, 1.6831775, 1.7549455, 1.5636216, 2.1941435, 0.9653138, 1.0569886,
    0.8419489, 0.7729953, 1.8955938, 0.9468418, 0.79968095, 0.449889, 0.71974, 0.6936293,
    2.961095, 2.7694199, 3.0496185, 2.1088054, 3.2762263, 3.1627357, 2.2816813, 2.6127844,
];

pub struct VaeLayerWeights {
    pub qkv: LinearBf16,
    pub out_proj: LinearBf16,
    pub w1: LinearBf16,
    pub w2: LinearBf16,
    pub norm1: Vec<f32>,
    pub norm2: Vec<f32>,
    /// Per-layer residual scales; `None` means a plain add.
    pub scale1: Option<Vec<f32>>,
    pub scale2: Option<Vec<f32>>,
}

pub struct VaeDecoderWeights {
    pub post_quant: LinearBf16,
    pub x_embed: LinearBf16,
    pub reg_tokens: Vec<f32>, // [VAE_REG, VAE_DIM]
    pub mask_token: Vec<f32>, // [VAE_DIM]
    pub layers: Vec<VaeLayerWeights>,
    pub norm_out_w: Vec<f32>,
    pub norm_out_b: Vec<f32>,
    pub proj_out: LinearBf16,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

/// `[seq, 16]` (cos, sin) pairs for the 2-D RoPE of one tile.
pub fn vae_rope2d(h_lat: usize, w_lat: usize) -> Vec<(f32, f32)> {
    let num_patches = h_lat * w_lat;
    let seq = num_patches + VAE_SUFFIX;
    let mut rope = vec![(1.0f32, 0.0f32); seq * VAE_ROPE_PAIRS];
    for r in 0..num_patches {
        let y = r / w_lat;
        let x = r % w_lat;
        let coords = [
            2.0 * ((y as f32 + 0.5) / h_lat as f32) - 1.0,
            2.0 * ((x as f32 + 0.5) / w_lat as f32) - 1.0,
        ];
        for axis in 0..2 {
            for k in 0..8 {
                let angle =
                    2.0 * std::f32::consts::PI * coords[axis] * VAE_THETA.powf(-(k as f32) * 0.125);
                rope[r * VAE_ROPE_PAIRS + axis * 8 + k] = (angle.cos(), angle.sin());
            }
        }
    }
    rope
}

/// Split-half rotation on the first `2 * pairs` dims of a head vector: dim `p` rotates
/// against dim `p + pairs` (ComfyUI's `rms_rope_split_half`, `rot_dim = 2 * pairs`).
fn rope_split_half(x: &[f32], rope: &[(f32, f32)], out: &mut [f32]) {
    out.copy_from_slice(x);
    for (p, &(c, s)) in rope.iter().enumerate() {
        if p + rope.len() >= x.len() {
            break;
        }
        let a = x[p];
        let b = x[p + rope.len()];
        out[p] = a * c - b * s;
        out[p + rope.len()] = a * s + b * c;
    }
}

/// Per-head RMS norm without an affine weight (the VAE's `qk_rms`), as tela applies it
/// before RoPE.
fn rms_norm_head_plain(x: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0f32 / (ss / x.len() as f32 + eps).sqrt();
    x.iter().map(|&v| v * inv).collect()
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0f32 / (ss / x.len() as f32 + eps).sqrt();
    x.iter().zip(w).map(|(&v, &g)| to_bf16(v * inv * g)).collect()
}

fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0f32 / (var + eps).sqrt();
    (0..x.len())
        .map(|i| to_bf16((x[i] - mean) * inv * w[i] + b[i]))
        .collect()
}

/// `z = latent * std + mean`, packed to `[num_patches, 24]`.
pub fn denormalize_latent(
    latent: &[f32],
    h_lat: usize,
    w_lat: usize,
    mean: &[f32],
    std: &[f32],
) -> Vec<f32> {
    let n = h_lat * w_lat;
    let mut z = vec![0.0f32; n * VAE_LATENT_CHANNELS];
    for p in 0..n {
        for c in 0..VAE_LATENT_CHANNELS {
            // latent arrives channel-major: [24, num_patches]
            z[p * VAE_LATENT_CHANNELS + c] = latent[c * n + p] * std[c] + mean[c];
        }
    }
    z
}

/// Embedding + suffix tokens: `[seq, VAE_DIM]`.
pub fn vae_embed(weights: &VaeDecoderWeights, z: &[f32], num_patches: usize) -> Vec<f32> {
    let mut toks = weights.post_quant.forward(z, num_patches);
    for t in toks.iter_mut() {
        *t = to_bf16(*t);
    }
    let mut x = weights.x_embed.forward(&toks, num_patches);
    for v in x.iter_mut() {
        *v = to_bf16(*v);
    }
    let seq = num_patches + VAE_SUFFIX;
    x.resize(seq * VAE_DIM, 0.0);
    x[num_patches * VAE_DIM..(num_patches + VAE_REG) * VAE_DIM]
        .copy_from_slice(&weights.reg_tokens);
    x[(num_patches + VAE_REG) * VAE_DIM..seq * VAE_DIM].copy_from_slice(&weights.mask_token);
    x
}

/// One decoder layer, in place.
pub fn vae_layer_forward(
    x: &mut [f32],
    seq: usize,
    layer: &VaeLayerWeights,
    rope: &[(f32, f32)],
    eps: f32,
) {
    let dim = VAE_DIM;
    let kv = VAE_HEADS * VAE_HEAD_DIM;

    let mut normed = vec![0.0f32; seq * dim];
    for r in 0..seq {
        let n = rms_norm(&x[r * dim..(r + 1) * dim], &layer.norm1, eps);
        normed[r * dim..(r + 1) * dim].copy_from_slice(&n);
    }
    let qkv: Vec<f32> = layer.qkv.forward(&normed, seq).iter().map(|&v| to_bf16(v)).collect();

    // qkv is interleaved per head: [q(64) k(64) v(64)] per head.
    let mut q = vec![0.0f32; seq * kv];
    let mut k = vec![0.0f32; seq * kv];
    let mut v = vec![0.0f32; seq * kv];
    for r in 0..seq {
        for h in 0..VAE_HEADS {
            let base = r * 3 * kv + h * 3 * VAE_HEAD_DIM;
            let dst = r * kv + h * VAE_HEAD_DIM;
            let qh = &qkv[base..base + VAE_HEAD_DIM];
            let kh = &qkv[base + VAE_HEAD_DIM..base + 2 * VAE_HEAD_DIM];
            let vh = &qkv[base + 2 * VAE_HEAD_DIM..base + 3 * VAE_HEAD_DIM];
            let qn = rms_norm_head_plain(qh, eps);
            let kn = rms_norm_head_plain(kh, eps);
            rope_split_half(&qn, &rope[r * VAE_ROPE_PAIRS..(r + 1) * VAE_ROPE_PAIRS], &mut q[dst..dst + VAE_HEAD_DIM]);
            rope_split_half(&kn, &rope[r * VAE_ROPE_PAIRS..(r + 1) * VAE_ROPE_PAIRS], &mut k[dst..dst + VAE_HEAD_DIM]);
            v[dst..dst + VAE_HEAD_DIM].copy_from_slice(vh);
        }
    }

    let scale = 1.0f32 / (VAE_HEAD_DIM as f32).sqrt();
    let mut attn = vec![0.0f32; seq * kv];
    let mut scores = vec![0.0f32; seq];
    for h in 0..VAE_HEADS {
        for i in 0..seq {
            let qoff = i * kv + h * VAE_HEAD_DIM;
            let mut max = f32::NEG_INFINITY;
            for j in 0..seq {
                let koff = j * kv + h * VAE_HEAD_DIM;
                let mut dot = 0.0f32;
                for d in 0..VAE_HEAD_DIM {
                    dot += q[qoff + d] * k[koff + d];
                }
                scores[j] = dot * scale;
                max = max.max(scores[j]);
            }
            let mut sum = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - max).exp();
                sum += *s;
            }
            let inv = 1.0f32 / sum;
            for j in 0..seq {
                let p = scores[j] * inv;
                let voff = j * kv + h * VAE_HEAD_DIM;
                for d in 0..VAE_HEAD_DIM {
                    attn[qoff + d] += p * v[voff + d];
                }
            }
        }
    }
    for a in attn.iter_mut() {
        *a = to_bf16(*a);
    }

    let out: Vec<f32> = layer.out_proj.forward(&attn, seq).iter().map(|&v| to_bf16(v)).collect();
    match &layer.scale1 {
        Some(sc) => {
            for i in 0..seq * dim {
                x[i] = to_bf16(x[i] + out[i] * sc[i % dim]);
            }
        }
        None => {
            for i in 0..seq * dim {
                x[i] = to_bf16(x[i] + out[i]);
            }
        }
    }

    for r in 0..seq {
        let n = rms_norm(&x[r * dim..(r + 1) * dim], &layer.norm2, eps);
        normed[r * dim..(r + 1) * dim].copy_from_slice(&n);
    }
    let w1: Vec<f32> = layer.w1.forward(&normed, seq).iter().map(|&v| to_bf16(v)).collect();
    let inner = w1.len() / seq / 2;
    let mut mid = vec![0.0f32; seq * inner];
    for r in 0..seq {
        for c in 0..inner {
            let g = w1[r * inner * 2 + c];
            let u = w1[r * inner * 2 + inner + c];
            mid[r * inner + c] = to_bf16(crate::norm::silu(g) * u);
        }
    }
    let out2: Vec<f32> = layer.w2.forward(&mid, seq).iter().map(|&v| to_bf16(v)).collect();
    match &layer.scale2 {
        Some(sc) => {
            for i in 0..seq * dim {
                x[i] = to_bf16(x[i] + out2[i] * sc[i % dim]);
            }
        }
        None => {
            for i in 0..seq * dim {
                x[i] = to_bf16(x[i] + out2[i]);
            }
        }
    }
}

/// Decode to `[3, 16*h_lat, 16*w_lat]` in `[0, 1]`.
///
/// `n_layers` lets tests run a prefix of the stack.
pub fn vae_decode(
    latent: &[f32],
    h_lat: usize,
    w_lat: usize,
    weights: &VaeDecoderWeights,
    n_layers: usize,
    eps: f32,
) -> Vec<f32> {
    let num_patches = h_lat * w_lat;
    let seq = num_patches + VAE_SUFFIX;
    let z = denormalize_latent(latent, h_lat, w_lat, &weights.latents_mean, &weights.latents_std);
    let mut x = vae_embed(weights, &z, num_patches);
    let rope = vae_rope2d(h_lat, w_lat);
    let layers = n_layers.min(weights.layers.len());
    for layer in weights.layers.iter().take(layers) {
        vae_layer_forward(&mut x, seq, layer, &rope, eps);
    }

    // Head: LayerNorm over the patch tokens only, then proj_out 鈫?3*16*16 per token.
    let mut head_in = vec![0.0f32; num_patches * VAE_DIM];
    for p in 0..num_patches {
        let n = layer_norm(
            &x[p * VAE_DIM..(p + 1) * VAE_DIM],
            &weights.norm_out_w,
            &weights.norm_out_b,
            eps,
        );
        head_in[p * VAE_DIM..(p + 1) * VAE_DIM].copy_from_slice(&n);
    }
    let px: Vec<f32> = weights.proj_out.forward(&head_in, num_patches).iter().map(|&v| to_bf16(v)).collect();

    // Unpatchify: token p at (y, x) owns the 16x16 RGB block at (16y, 16x).
    let h = h_lat * VAE_PATCH;
    let w = w_lat * VAE_PATCH;
    let mut img = vec![0.0f32; 3 * h * w];
    for p in 0..num_patches {
        let ty = p / w_lat;
        let tx = p % w_lat;
        for c in 0..3 {
            for iy in 0..VAE_PATCH {
                for ix in 0..VAE_PATCH {
                    let val = px[p * VAE_PROJ + c * VAE_PATCH * VAE_PATCH + iy * VAE_PATCH + ix];
                    let y = ty * VAE_PATCH + iy;
                    let xx = tx * VAE_PATCH + ix;
                    img[c * h * w + y * w + xx] = val;
                }
            }
        }
    }
    // finalize_frames_kernel: pixels come out in ImageNet-normalised space.
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];
    for c in 0..3 {
        for i in 0..h * w {
            let v = img[c * h * w + i] * STD[c] + MEAN[c];
            img[c * h * w + i] = v.clamp(0.0, 1.0);
        }
    }
    img
}

