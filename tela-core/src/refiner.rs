//! Token refiner: the two full-precision blocks that turn Qwen3-VL states into DiT context.
//!
//! Mirrors `run_refiner` in `models/h3/dit.cpp`:
//!
//! ```text
//! x = condition_proj(states)               # [rows, 5120] -> [rows, 5376]
//! for block in refiner (2, bf16 weights):
//!     x += out_linear( attend( qkv_linear( rmsnorm(x, norm1) ) ) )
//!     x += fc2_linear( swiglu( fc1_linear( rmsnorm(x, norm2) ) ) )
//! text = final_norm(x)
//! ```
//!
//! There is no modulation here (the gate is a constant 1), and the attention is unmasked
//! over the text rows only. Refiner Q/K receive RMSNorm with no positional
//! rotation. tela initializes a separate all-zero `text_rope` table for these
//! two blocks. The Qwen tower and the joint DiT still apply their own RoPE.

use crate::block::{HEAD_DIM, HEADS};
use crate::linear_bf16::LinearBf16;
use crate::norm::{silu, to_bf16};

pub struct RefinerBlockWeights {
    pub qkv: LinearBf16,
    pub out_proj: LinearBf16,
    pub fc1: LinearBf16,
    pub fc2: LinearBf16,
    pub norm1: Vec<f32>,
    pub norm2: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

pub struct RefinerWeights {
    pub condition_proj: LinearBf16,
    pub blocks: Vec<RefinerBlockWeights>,
    pub final_norm: Vec<f32>,
}

fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0f32 / (ss / x.len() as f32 + eps).sqrt();
    x.iter()
        .zip(weight.iter())
        .map(|(&v, &w)| to_bf16(v * inv * w))
        .collect()
}

fn rms_norm_head(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    rms_norm(x, weight, eps)
}

/// The refiner's position table is identically zero. Keep the public helper
/// for callers inspecting the reference layout.
pub fn text_rope_angles(rows: usize, inv_freq: &[f32]) -> Vec<f32> {
    vec![0.0; rows * 3 * inv_freq.len()]
}

/// Run the refiner chain on `[rows, text_dim]` states.
pub fn refiner_forward(
    states: &[f32],
    rows: usize,
    weights: &RefinerWeights,
    _inv_freq: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut x = weights.condition_proj.forward(states, rows);
    for v in x.iter_mut() {
        *v = to_bf16(*v);
    }
    let hidden = weights.final_norm.len();
    let kv_dim = HEADS * HEAD_DIM;

    for block in &weights.blocks {
        // ---- attention
        let mut normed = vec![0.0f32; rows * hidden];
        for r in 0..rows {
            let n = rms_norm(&x[r * hidden..(r + 1) * hidden], &block.norm1, eps);
            normed[r * hidden..(r + 1) * hidden].copy_from_slice(&n);
        }
        let qkv: Vec<f32> = block
            .qkv
            .forward(&normed, rows)
            .iter()
            .map(|&v| to_bf16(v))
            .collect();

        let mut q = vec![0.0f32; rows * kv_dim];
        let mut k = vec![0.0f32; rows * kv_dim];
        let mut v = vec![0.0f32; rows * kv_dim];
        for r in 0..rows {
            for head in 0..HEADS {
                let base = r * 3 * kv_dim + head * HEAD_DIM;
                let qn = rms_norm_head(&qkv[base..base + HEAD_DIM], &block.q_norm, eps);
                let kn = rms_norm_head(&qkv[base + kv_dim..base + kv_dim + HEAD_DIM], &block.k_norm, eps);
                let dst = r * kv_dim + head * HEAD_DIM;
                q[dst..dst + HEAD_DIM].copy_from_slice(&qn);
                k[dst..dst + HEAD_DIM].copy_from_slice(&kn);
                v[dst..dst + HEAD_DIM]
                    .copy_from_slice(&qkv[base + 2 * kv_dim..base + 2 * kv_dim + HEAD_DIM]);
            }
        }

        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let mut attn = vec![0.0f32; rows * kv_dim];
        let mut scores = vec![0.0f32; rows];
        for head in 0..HEADS {
            for i in 0..rows {
                let qoff = i * kv_dim + head * HEAD_DIM;
                let mut max = f32::NEG_INFINITY;
                for j in 0..rows {
                    let koff = j * kv_dim + head * HEAD_DIM;
                    let mut dot = 0.0f32;
                    for d in 0..HEAD_DIM {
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
                for j in 0..rows {
                    let p = scores[j] * inv;
                    let voff = j * kv_dim + head * HEAD_DIM;
                    for d in 0..HEAD_DIM {
                        attn[qoff + d] += p * v[voff + d];
                    }
                }
            }
        }
        for a in attn.iter_mut() {
            *a = to_bf16(*a);
        }

        let proj: Vec<f32> = block
            .out_proj
            .forward(&attn, rows)
            .iter()
            .map(|&v| to_bf16(v))
            .collect();
        for i in 0..rows * hidden {
            x[i] = to_bf16(x[i] + proj[i]);
        }

        // ---- mlp
        for r in 0..rows {
            let n = rms_norm(&x[r * hidden..(r + 1) * hidden], &block.norm2, eps);
            normed[r * hidden..(r + 1) * hidden].copy_from_slice(&n);
        }
        let fc1: Vec<f32> = block
            .fc1
            .forward(&normed, rows)
            .iter()
            .map(|&v| to_bf16(v))
            .collect();
        let inner = fc1.len() / rows / 2;
        let mut mid = vec![0.0f32; rows * inner];
        for r in 0..rows {
            for c in 0..inner {
                let g = fc1[r * inner * 2 + c];
                let u = fc1[r * inner * 2 + inner + c];
                mid[r * inner + c] = to_bf16(silu(g) * u);
            }
        }
        let proj: Vec<f32> = block
            .fc2
            .forward(&mid, rows)
            .iter()
            .map(|&v| to_bf16(v))
            .collect();
        for i in 0..rows * hidden {
            x[i] = to_bf16(x[i] + proj[i]);
        }
    }

    for r in 0..rows {
        let n = rms_norm(&x[r * hidden..(r + 1) * hidden], &weights.final_norm, eps);
        x[r * hidden..(r + 1) * hidden].copy_from_slice(&n);
    }
    x
}
