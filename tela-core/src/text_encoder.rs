//! Qwen3-VL-32B text tower (the 50-layer cut used for H3 conditioning).
//!
//! Ported from `tela-rocm/text_encoder.py`:
//!
//! ```text
//! x = embed(ids)                                   # [S, 5120]
//! for 50 layers:
//!     h  = rmsnorm(x, input_norm)                  # eps 1e-6
//!     q  = q_proj(h)   k = k_proj(h)   v = v_proj(h)
//!     q  = rmsnorm(q, q_norm) over head_dim        # per head, 128 wide
//!     k  = rmsnorm(k, k_norm)
//!     rope: half-split rotation with freqs = pos * inv_freq   (theta 5e6)
//!     attn = sdpa(q, k, v, causal) with GQA 64:8
//!     x += o_proj(attn)
//!     h  = rmsnorm(x, post_norm)
//!     x += down_proj(silu(gate_proj(h)) * up_proj(h))
//! return x                                          # no final norm
//! ```
//!
//! Text-only prompts put the same coordinate on every MRoPE axis, so the (24,20,20)
//! sectioning collapses to one 64-wide frequency table.

use crate::convrot::ConvRotInt8Linear;
use crate::convrot::hadamard256_cached;
use crate::norm::{silu, to_bf16};

pub const TE_HIDDEN: usize = 5120;
pub const TE_Q_HEADS: usize = 64;
pub const TE_KV_HEADS: usize = 8;
pub const TE_HEAD_DIM: usize = 128;
pub const TE_EPS: f32 = 1e-6;
pub const TE_THETA: f32 = 5_000_000.0;

pub struct TeLayerWeights {
    pub q: ConvRotInt8Linear,
    pub k: ConvRotInt8Linear,
    pub v: ConvRotInt8Linear,
    pub o: ConvRotInt8Linear,
    pub gate: ConvRotInt8Linear,
    pub up: ConvRotInt8Linear,
    pub down: ConvRotInt8Linear,
    pub input_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

pub struct TeWeights {
    /// `[vocab, 5120]`, row-major.
    pub embed: Vec<f32>,
    pub vocab: usize,
    pub layers: Vec<TeLayerWeights>,
}

/// `inv_freq` for the RoPE: `1 / theta^(2i/head_dim)`, `head_dim/2` entries.
pub fn te_inv_freq() -> Vec<f32> {
    (0..TE_HEAD_DIM / 2)
        .map(|i| 1.0 / TE_THETA.powf((2 * i) as f32 / TE_HEAD_DIM as f32))
        .collect()
}

fn rms(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0f32 / (ss / x.len() as f32 + eps).sqrt();
    x.iter().zip(w).map(|(&v, &g)| to_bf16(v * inv * g)).collect()
}

/// Half-split rotation over the full head (64 angles shared by both halves).
fn rotate_half(x: &[f32], cos: &[f32], sin: &[f32], out: &mut [f32]) {
    let half = TE_HEAD_DIM / 2;
    for i in 0..half {
        let a = x[i];
        let b = x[i + half];
        out[i] = a * cos[i] - b * sin[i];
        out[i + half] = a * sin[i] + b * cos[i];
    }
}

/// Run `n_layers` of the tower; returns `[S, 5120]` hidden states.
pub fn te_forward(
    ids: &[usize],
    weights: &TeWeights,
    n_layers: usize,
    eps: f32,
) -> Vec<f32> {
    let s = ids.len();
    let hidden = TE_HIDDEN;
    let qdim = TE_Q_HEADS * TE_HEAD_DIM;
    let kdim = TE_KV_HEADS * TE_HEAD_DIM;

    let mut x = vec![0.0f32; s * hidden];
    for (r, &id) in ids.iter().enumerate() {
        assert!(id < weights.vocab, "token id {id} outside the vocabulary");
        x[r * hidden..(r + 1) * hidden]
            .copy_from_slice(&weights.embed[id * hidden..(id + 1) * hidden]);
    }
    for v in x.iter_mut() {
        *v = to_bf16(*v);
    }

    let inv_freq = te_inv_freq();
    // freqs[s][j] = pos_s * inv_freq[j]; cos/sin are shared by both halves of the head.
    let mut cos = vec![0.0f32; s * (TE_HEAD_DIM / 2)];
    let mut sin = vec![0.0f32; s * (TE_HEAD_DIM / 2)];
    for r in 0..s {
        for j in 0..TE_HEAD_DIM / 2 {
            let a = r as f32 * inv_freq[j];
            cos[r * (TE_HEAD_DIM / 2) + j] = to_bf16(a.cos());
            sin[r * (TE_HEAD_DIM / 2) + j] = to_bf16(a.sin());
        }
    }

    let layers = n_layers.min(weights.layers.len());
    let rep = TE_Q_HEADS / TE_KV_HEADS;
    for layer in weights.layers.iter().take(layers) {
        // ---- attention
        let mut h = vec![0.0f32; s * hidden];
        for r in 0..s {
            let n = rms(&x[r * hidden..(r + 1) * hidden], &layer.input_norm, eps);
            h[r * hidden..(r + 1) * hidden].copy_from_slice(&n);
        }
        let q: Vec<f32> = layer.q.forward(&h, s, hadamard256_cached()).iter().map(|&v| to_bf16(v)).collect();
        let k: Vec<f32> = layer.k.forward(&h, s, hadamard256_cached()).iter().map(|&v| to_bf16(v)).collect();
        let v: Vec<f32> = layer.v.forward(&h, s, hadamard256_cached()).iter().map(|&v| to_bf16(v)).collect();

        // per-head norm + rope
        let mut qr = vec![0.0f32; s * qdim];
        let mut kr = vec![0.0f32; s * kdim];
        for r in 0..s {
            let c = &cos[r * (TE_HEAD_DIM / 2)..(r + 1) * (TE_HEAD_DIM / 2)];
            let sn = &sin[r * (TE_HEAD_DIM / 2)..(r + 1) * (TE_HEAD_DIM / 2)];
            for hd in 0..TE_Q_HEADS {
                let src = &q[r * qdim + hd * TE_HEAD_DIM..r * qdim + (hd + 1) * TE_HEAD_DIM];
                let n = rms(src, &layer.q_norm, eps);
                rotate_half(&n, c, sn, &mut qr[r * qdim + hd * TE_HEAD_DIM..][..TE_HEAD_DIM]);
            }
            for hd in 0..TE_KV_HEADS {
                let src = &k[r * kdim + hd * TE_HEAD_DIM..r * kdim + (hd + 1) * TE_HEAD_DIM];
                let n = rms(src, &layer.k_norm, eps);
                rotate_half(&n, c, sn, &mut kr[r * kdim + hd * TE_HEAD_DIM..][..TE_HEAD_DIM]);
            }
        }

        // causal attention with GQA expansion
        let scale = 1.0f32 / (TE_HEAD_DIM as f32).sqrt();
        let mut attn = vec![0.0f32; s * qdim];
        let mut scores = vec![0.0f32; s];
        for hd in 0..TE_Q_HEADS {
            let kv_head = hd / rep;
            for i in 0..s {
                let qo = i * qdim + hd * TE_HEAD_DIM;
                let mut max = f32::NEG_INFINITY;
                for j in 0..=i {
                    let ko = j * kdim + kv_head * TE_HEAD_DIM;
                    let mut dot = 0.0f32;
                    for d in 0..TE_HEAD_DIM {
                        dot += qr[qo + d] * kr[ko + d];
                    }
                    scores[j] = dot * scale;
                    max = max.max(scores[j]);
                }
                let mut sum = 0.0f32;
                for j in 0..=i {
                    scores[j] = (scores[j] - max).exp();
                    sum += scores[j];
                }
                let inv = 1.0f32 / sum;
                for j in 0..=i {
                    let p = scores[j] * inv;
                    let vo = j * kdim + kv_head * TE_HEAD_DIM;
                    for d in 0..TE_HEAD_DIM {
                        attn[qo + d] += p * v[vo + d];
                    }
                }
            }
        }
        for a in attn.iter_mut() {
            *a = to_bf16(*a);
        }

        let proj: Vec<f32> = layer.o.forward(&attn, s, hadamard256_cached()).iter().map(|&v| to_bf16(v)).collect();
        for i in 0..s * hidden {
            x[i] = to_bf16(x[i] + proj[i]);
        }

        // ---- mlp
        let h2 = {
            let mut h2 = vec![0.0f32; s * hidden];
            for r in 0..s {
                let n = rms(&x[r * hidden..(r + 1) * hidden], &layer.post_norm, eps);
                h2[r * hidden..(r + 1) * hidden].copy_from_slice(&n);
            }
            h2
        };
        let gate: Vec<f32> = layer.gate.forward(&h2, s, hadamard256_cached()).iter().map(|&v| to_bf16(v)).collect();
        let up: Vec<f32> = layer.up.forward(&h2, s, hadamard256_cached()).iter().map(|&v| to_bf16(v)).collect();
        let mut act = vec![0.0f32; s * 25600];
        for i in 0..s * 25600 {
            act[i] = to_bf16(silu(gate[i]) * up[i]);
        }
        let down: Vec<f32> = layer.down.forward(&act, s, hadamard256_cached()).iter().map(|&v| to_bf16(v)).collect();
        for i in 0..s * hidden {
            x[i] = to_bf16(x[i] + down[i]);
        }
    }
    x
}

/// Full 50-layer tower.
pub fn te_forward_full(ids: &[usize], weights: &TeWeights) -> Vec<f32> {
    te_forward(ids, weights, weights.layers.len(), TE_EPS)
}


/// Streaming variant: the caller supplies one layer at a time (so a 25 GB tower never has
/// to be resident). `embed` is the `[vocab, 5120]` table, `provider(i)` returns layer `i`.
pub fn te_forward_streaming<P>(
    embeds: &[f32],
    n_layers: usize,
    provider: P,
    eps: f32,
) -> Vec<f32>
where
    P: FnMut(usize) -> TeLayerWeights,
{
    te_forward_multimodal(embeds, n_layers, provider, eps, None)
}

/// Qwen3-VL text tower with optional merged image embeddings and DeepStack.
pub fn te_forward_multimodal<P>(
    embeds: &[f32],
    n_layers: usize,
    mut provider: P,
    eps: f32,
    vision: Option<&crate::reference::VisionPrompt>,
) -> Vec<f32>
where
    P: FnMut(usize) -> TeLayerWeights,
{
    let hidden = TE_HIDDEN;
    let s = embeds.len() / hidden;
    assert_eq!(embeds.len(), s * hidden, "embeds must be [s, {TE_HIDDEN}]");
    let qdim = TE_Q_HEADS * TE_HEAD_DIM;
    let kdim = TE_KV_HEADS * TE_HEAD_DIM;

    let mut x = embeds.to_vec();
    if let Some(p) = vision { p.embed(&mut x); }
    for v in x.iter_mut() {
        *v = to_bf16(*v);
    }

    let inv_freq = te_inv_freq();
    let half = TE_HEAD_DIM / 2;
    let mut cos = vec![0.0f32; s * half];
    let mut sin = vec![0.0f32; s * half];
    for r in 0..s {
        for j in 0..half {
            let a = vision.map_or(r, |p| p.coordinate(r, j)) as f32 * inv_freq[j];
            cos[r * half + j] = to_bf16(a.cos());
            sin[r * half + j] = to_bf16(a.sin());
        }
    }

    let rep = TE_Q_HEADS / TE_KV_HEADS;
    let trace = std::env::var("TELA_TE_TRACE").is_ok();
    for i in 0..n_layers {
        let t_load = std::time::Instant::now();
        let layer = provider(i);
        let load = t_load.elapsed();
        let mut mark = std::time::Instant::now();
        let mut lap = || {
            let now = std::time::Instant::now();
            let d = now - mark;
            mark = now;
            d
        };
        let mut h = vec![0.0f32; s * hidden];
        for r in 0..s {
            let nr = rms(&x[r * hidden..(r + 1) * hidden], &layer.input_norm, eps);
            h[r * hidden..(r + 1) * hidden].copy_from_slice(&nr);
        }
        let d_norm = lap();
        let q: Vec<f32> = layer.q.forward(&h, s, hadamard256_cached()).iter().map(|&v| to_bf16(v)).collect();
        let d_q = lap();
        let k: Vec<f32> = layer.k.forward(&h, s, hadamard256_cached()).iter().map(|&v| to_bf16(v)).collect();
        let d_k = lap();
        let v: Vec<f32> = layer.v.forward(&h, s, hadamard256_cached()).iter().map(|&v| to_bf16(v)).collect();
        let d_v = lap();

        let mut qr = vec![0.0f32; s * qdim];
        let mut kr = vec![0.0f32; s * kdim];
        for r in 0..s {
            let c = &cos[r * half..(r + 1) * half];
            let sn = &sin[r * half..(r + 1) * half];
            for hd in 0..TE_Q_HEADS {
                let src = &q[r * qdim + hd * TE_HEAD_DIM..r * qdim + (hd + 1) * TE_HEAD_DIM];
                let nn = rms(src, &layer.q_norm, eps);
                rotate_half(&nn, c, sn, &mut qr[r * qdim + hd * TE_HEAD_DIM..][..TE_HEAD_DIM]);
            }
            for hd in 0..TE_KV_HEADS {
                let src = &k[r * kdim + hd * TE_HEAD_DIM..r * kdim + (hd + 1) * TE_HEAD_DIM];
                let nn = rms(src, &layer.k_norm, eps);
                rotate_half(&nn, c, sn, &mut kr[r * kdim + hd * TE_HEAD_DIM..][..TE_HEAD_DIM]);
            }
        }

        let scale = 1.0f32 / (TE_HEAD_DIM as f32).sqrt();
        let mut attn = vec![0.0f32; s * qdim];
        let mut scores = vec![0.0f32; s];
        for hd in 0..TE_Q_HEADS {
            let kv_head = hd / rep;
            for i2 in 0..s {
                let qo = i2 * qdim + hd * TE_HEAD_DIM;
                let mut max = f32::NEG_INFINITY;
                for j in 0..=i2 {
                    let ko = j * kdim + kv_head * TE_HEAD_DIM;
                    let mut dot = 0.0f32;
                    for d in 0..TE_HEAD_DIM {
                        dot += qr[qo + d] * kr[ko + d];
                    }
                    scores[j] = dot * scale;
                    max = max.max(scores[j]);
                }
                let mut sum = 0.0f32;
                for j in 0..=i2 {
                    scores[j] = (scores[j] - max).exp();
                    sum += scores[j];
                }
                let inv = 1.0f32 / sum;
                for j in 0..=i2 {
                    let p = scores[j] * inv;
                    let vo = j * kdim + kv_head * TE_HEAD_DIM;
                    for d in 0..TE_HEAD_DIM {
                        attn[qo + d] += p * v[vo + d];
                    }
                }
            }
        }
        for a in attn.iter_mut() {
            *a = to_bf16(*a);
        }

        let d_attn = lap();
        let proj: Vec<f32> = layer.o.forward(&attn, s, hadamard256_cached()).iter().map(|&v| to_bf16(v)).collect();
        let d_o = lap();
        for i2 in 0..s * hidden {
            x[i2] = to_bf16(x[i2] + proj[i2]);
        }

        let mut h2 = vec![0.0f32; s * hidden];
        for r in 0..s {
            let nr = rms(&x[r * hidden..(r + 1) * hidden], &layer.post_norm, eps);
            h2[r * hidden..(r + 1) * hidden].copy_from_slice(&nr);
        }
        let d_norm2 = lap();
        let gate: Vec<f32> = layer.gate.forward(&h2, s, hadamard256_cached()).iter().map(|&v| to_bf16(v)).collect();
        let d_gate = lap();
        let up: Vec<f32> = layer.up.forward(&h2, s, hadamard256_cached()).iter().map(|&v| to_bf16(v)).collect();
        let d_up = lap();
        let mut act = vec![0.0f32; s * 25600];
        for i2 in 0..s * 25600 {
            act[i2] = to_bf16(silu(gate[i2]) * up[i2]);
        }
        let d_act = lap();
        let down: Vec<f32> = layer.down.forward(&act, s, hadamard256_cached()).iter().map(|&v| to_bf16(v)).collect();
        let d_down = lap();
        for i2 in 0..s * hidden {
            x[i2] = to_bf16(x[i2] + down[i2]);
        }
        if let Some(p) = vision { p.inject(i, &mut x); }
        if trace && (i < 2 || i % 10 == 0) {
            eprintln!(
                "te trace layer {i}: load {load:.0?} norm {d_norm:.1?} q {d_q:.1?} k {d_k:.1?} v {d_v:.1?} attn {d_attn:.1?} o {d_o:.1?} norm2 {d_norm2:.1?} gate {d_gate:.1?} up {d_up:.1?} act {d_act:.1?} down {d_down:.1?}"
            );
        }
    }
    x
}

