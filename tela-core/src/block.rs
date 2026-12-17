//! One MiniMax-H3 image DiT block, in f32 on the CPU.
//!
//! Follows `run_block_impl` in `models/h3/dit.cpp` and its Python twin
//! (`tela-rocm/dit.py::Dit._run_blocks`):
//!
//! ```text
//! msa  = ada_norm(h, norm1, shift_msa, scale_msa)
//! attn = out_proj( sdpa( rope(rmsnorm(qkv(msa).q, q_norm)),
//!                        rope(rmsnorm(qkv(msa).k, k_norm)),
//!                        qkv(msa).v ) )
//! h    = h + attn * gate_msa
//! mlp  = fc2( silu(fc1(ada_norm(h, norm2, shift_mlp, scale_mlp)).gate)
//!             * fc1(...).up )
//! h    = h + mlp * gate_mlp
//! ```
//!
//! Layout facts that are easy to get wrong:
//!   * the pack is `[text | image]` and **attention is unmasked** 閳?every row sees every row;
//!   * RoPE is "split-half": dims `0..48` rotate against `48..96`, dims `96..128` are left
//!     alone (`rot = 96` out of `head_dim = 128`);
//!   * modulation rows are indexed `timestep_index * 3 + SEG_TAG[kind]`, with
//!     `SEG_TAG = {video: 0, text: 1, audio: 2}`.

use crate::convrot::ConvRotInt8Linear;
use crate::norm::{ada_rms_norm, silu, to_bf16};

pub const HEADS: usize = 56;
pub const HEAD_DIM: usize = 128;
pub const HIDDEN: usize = 5376;
pub const ROT_DIM: usize = 96;
pub const ROT_HALF: usize = ROT_DIM / 2;
/// Angle-count per row: 3 axes x 16 frequencies, which happens to equal ROT_HALF.
pub const ANGLE_DIM: usize = 48;

/// Segment tag used to pick the modulation row (matches tela's `SEG_TAG`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentKind {
    Video = 0,
    Text = 1,
    Audio = 2,
}

impl SegmentKind {
    pub fn tag(self) -> usize {
        self as usize
    }
}

/// The quantized linears of one block plus its norms.
pub struct BlockWeights {
    pub qkv: ConvRotInt8Linear,
    pub out_proj: ConvRotInt8Linear,
    pub fc1: ConvRotInt8Linear,
    pub fc2: ConvRotInt8Linear,
    pub norm1: Vec<f32>,
    pub norm2: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

/// AdaLN modulation materialised for the timesteps in play.
///
/// `rows` is `[num_timesteps * 3, 6 * hidden]`, i.e. row `t*3 + tag` holds
/// `[shift_msa | scale_msa | gate_msa | shift_mlp | scale_mlp | gate_mlp]`.
pub struct Modulation<'a> {
    pub rows: &'a [f32],
    pub hidden: usize,
}

impl Modulation<'_> {
    fn row(&self, timestep_index: usize, kind: SegmentKind) -> &[f32] {
        let stride = 6 * self.hidden;
        let idx = timestep_index * 3 + kind.tag();
        &self.rows[idx * stride..(idx + 1) * stride]
    }

    pub fn shift_msa(&self, t: usize, k: SegmentKind) -> &[f32] {
        &self.row(t, k)[..self.hidden]
    }
    pub fn scale_msa(&self, t: usize, k: SegmentKind) -> &[f32] {
        &self.row(t, k)[self.hidden..2 * self.hidden]
    }
    pub fn gate_msa(&self, t: usize, k: SegmentKind) -> &[f32] {
        &self.row(t, k)[2 * self.hidden..3 * self.hidden]
    }
    pub fn shift_mlp(&self, t: usize, k: SegmentKind) -> &[f32] {
        &self.row(t, k)[3 * self.hidden..4 * self.hidden]
    }
    pub fn scale_mlp(&self, t: usize, k: SegmentKind) -> &[f32] {
        &self.row(t, k)[4 * self.hidden..5 * self.hidden]
    }
    pub fn gate_mlp(&self, t: usize, k: SegmentKind) -> &[f32] {
        &self.row(t, k)[5 * self.hidden..6 * self.hidden]
    }
}

/// `[S, 48]` angles: per row, `t`-axis 16 freqs, then `h`, then `w`.
pub fn rope_angles(positions: &[[f32; 3]], inv_freq: &[f32]) -> Vec<f32> {
    let per_axis = inv_freq.len();
    let mut out = Vec::with_capacity(positions.len() * per_axis * 3);
    for p in positions {
        for axis in 0..3 {
            let pos = p[axis];
            for j in 0..per_axis {
                out.push(pos * inv_freq[j]);
            }
        }
    }
    out
}

/// Split-half rotation on the first `rot` dims of one head vector.
///
/// `out[..half] = a*cos - b*sin`, `out[half..rot] = a*sin + b*cos`, `out[rot..]` untouched.
pub fn rotate_half_split(x: &[f32], cos: &[f32], sin: &[f32], rot: usize, out: &mut [f32]) {
    let half = rot / 2;
    assert!(x.len() == out.len());
    assert!(cos.len() >= half && sin.len() >= half);
    for i in 0..half {
        let a = x[i];
        let b = x[i + half];
        out[i] = a * cos[i] - b * sin[i];
        out[i + half] = a * sin[i] + b * cos[i];
    }
    out[rot..].copy_from_slice(&x[rot..]);
}

fn rms_norm_head(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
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

/// Intermediates of one block pass, for stage-by-stage validation.
#[derive(Default)]
pub struct BlockStages {
    pub msa: Vec<f32>,
    pub qkv: Vec<f32>,
    pub attn: Vec<f32>,
    pub proj: Vec<f32>,
    pub h_after_attn: Vec<f32>,
    pub h2: Vec<f32>,
    pub fc1: Vec<f32>,
    pub act: Vec<f32>,
    pub mlp: Vec<f32>,
}

/// Full block forward on `[rows, hidden]`.
///
/// `segment_of_row` gives `(timestep_index, kind)` per row, so a pack mixing text and image
/// rows modulates each with its own row while still attending across the whole pack.
pub fn dit_block_forward(
    h: &mut [f32],
    rows: usize,
    weights: &BlockWeights,
    modulation: &Modulation<'_>,
    cos: &[f32],
    sin: &[f32],
    segment_of_row: &[(usize, SegmentKind)],
    eps: f32,
) -> BlockStages {
    let hidden = weights.norm1.len();
    assert_eq!(h.len(), rows * hidden);
    assert_eq!(segment_of_row.len(), rows);
    let kv_dim = HEADS * HEAD_DIM;

    // ---- attention half -------------------------------------------------
    let mut msa = vec![0.0f32; rows * hidden];
    for r in 0..rows {
        let (t, kind) = segment_of_row[r];
        let normed = ada_rms_norm(
            &h[r * hidden..(r + 1) * hidden],
            &weights.norm1,
            modulation.shift_msa(t, kind),
            modulation.scale_msa(t, kind),
            eps,
        );
        msa[r * hidden..(r + 1) * hidden].copy_from_slice(&normed);
    }

    let qkv = weights.qkv.forward(&msa, rows, &crate::convrot::hadamard256_cached());
    let qkv: Vec<f32> = qkv.iter().map(|&v| to_bf16(v)).collect();

    // q, k, v: [rows, heads, head_dim], with q/k normalised and rotated.
    let mut q = vec![0.0f32; rows * kv_dim];
    let mut k = vec![0.0f32; rows * kv_dim];
    let mut v = vec![0.0f32; rows * kv_dim];
    for r in 0..rows {
        let cos_r = &cos[r * ANGLE_DIM..(r + 1) * ANGLE_DIM];
        let sin_r = &sin[r * ANGLE_DIM..(r + 1) * ANGLE_DIM];
        for head in 0..HEADS {
            let src = r * 3 * kv_dim + head * HEAD_DIM;
            let qraw = &qkv[src..src + HEAD_DIM];
            let kraw = &qkv[src + kv_dim..src + kv_dim + HEAD_DIM];
            let vraw = &qkv[src + 2 * kv_dim..src + 2 * kv_dim + HEAD_DIM];

            let qn = rms_norm_head(qraw, &weights.q_norm, eps);
            let kn = rms_norm_head(kraw, &weights.k_norm, eps);
            let dst = r * kv_dim + head * HEAD_DIM;
            rotate_half_split(&qn, cos_r, sin_r, ROT_DIM, &mut q[dst..dst + HEAD_DIM]);
            rotate_half_split(&kn, cos_r, sin_r, ROT_DIM, &mut k[dst..dst + HEAD_DIM]);
            v[dst..dst + HEAD_DIM].copy_from_slice(vraw);
        }
    }

    // Unmasked softmax attention per head.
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
                let s = dot * scale;
                scores[j] = s;
                max = max.max(s);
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

    let proj = weights.out_proj.forward(&attn, rows, &crate::convrot::hadamard256_cached());
    let mut h_after_attn = Vec::new();
    for r in 0..rows {
        let (t, kind) = segment_of_row[r];
        let gate = modulation.gate_msa(t, kind);
        for c in 0..hidden {
            let idx = r * hidden + c;
            h[idx] = to_bf16(h[idx] + to_bf16(proj[idx]) * gate[c]);
        }
    }
    h_after_attn.extend_from_slice(&h[..rows * hidden]);

    // ---- mlp half --------------------------------------------------------
    let mut normed2 = vec![0.0f32; rows * hidden];
    for r in 0..rows {
        let (t, kind) = segment_of_row[r];
        let n = ada_rms_norm(
            &h[r * hidden..(r + 1) * hidden],
            &weights.norm2,
            modulation.shift_mlp(t, kind),
            modulation.scale_mlp(t, kind),
            eps,
        );
        normed2[r * hidden..(r + 1) * hidden].copy_from_slice(&n);
    }

    let fc1 = weights.fc1.forward(&normed2, rows, &crate::convrot::hadamard256_cached());
    let fc1: Vec<f32> = fc1.iter().map(|&v| to_bf16(v)).collect();
    let inner = fc1.len() / rows / 2;
    let mut act = vec![0.0f32; rows * inner];
    for r in 0..rows {
        for c in 0..inner {
            let g = fc1[r * inner * 2 + c];
            let u = fc1[r * inner * 2 + inner + c];
            act[r * inner + c] = to_bf16(silu(g) * u);
        }
    }
    let mlp = weights.fc2.forward(&act, rows, &crate::convrot::hadamard256_cached());
    for r in 0..rows {
        let (t, kind) = segment_of_row[r];
        let gate = modulation.gate_mlp(t, kind);
        for c in 0..hidden {
            let idx = r * hidden + c;
            h[idx] = to_bf16(h[idx] + to_bf16(mlp[idx]) * gate[c]);
        }
    }

    BlockStages { msa, qkv, attn, proj, h_after_attn, h2: normed2, fc1, act, mlp }
}





