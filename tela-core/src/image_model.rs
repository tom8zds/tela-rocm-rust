//! End-to-end forward of the MiniMax-H3 image DiT, plus the PDD sampling loop.
//!
//! Everything below the wrapper is already validated piece by piece:
//!   `adaln` (curve + projection), `norm` (AdaNorm/SwiGLU), `block` (attention + RoPE),
//!   `model` (patchify, positions, PDD head fusion), `vae` (decode).
//! This module only wires them in the order `MiniMaxH3ImageModel._forward` uses.

use crate::adaln::{project_adaln, sample_curve, CURVE_POINTS, CURVE_WIDTH};
use crate::block::{
    dit_block_forward, rope_angles, BlockWeights, Modulation, SegmentKind, HIDDEN,
};
use crate::linear_bf16::LinearBf16;
use crate::model::{
    fuse_pdd_head, pack_positions, patchify, pdd_head_weights, unpatchify, VIDEO_PATCH_DIM,
};
use crate::norm::to_bf16;

pub const PDD_STEPS: usize = 6;

/// Weights of the whole image model (one block per entry in `blocks`).
pub struct ImageModelWeights {
    pub video_patch_proj: LinearBf16,
    pub blocks: Vec<BlockWeights>,
    /// Per-block AdaLN projections: `[96768, 8]` weight, `[96768]` bias.
    pub block_adaln: Vec<(Vec<f32>, Vec<f32>)>,
    pub final_norm: Vec<f32>,
    /// `[2 * HIDDEN, 8]` and `[2 * HIDDEN]`.
    pub final_adaln_w: Vec<f32>,
    pub final_adaln_b: Vec<f32>,
    /// PDD head bank: `[PDD_STEPS * VIDEO_PATCH_DIM, HIDDEN]` and `[PDD_STEPS * VIDEO_PATCH_DIM]`.
    pub video_out_w: Vec<f32>,
    pub video_out_b: Vec<f32>,
    pub curve_table: Vec<f32>,
    pub inv_freq: Vec<f32>,
}

/// One model evaluation at `sigma`.
///
/// Returns the **velocity** in latent space, already negated exactly like the reference
/// (`return -out`), shaped `[24, h_lat, w_lat]`.
#[allow(clippy::too_many_arguments)]
pub fn image_forward(
    latent: &[f32],
    h_lat: usize,
    w_lat: usize,
    text_states: &[f32],
    text_len: usize,
    sigma: f32,
    step_index: usize,
    weights: &ImageModelWeights,
    n_blocks: usize,
    eps: f32,
) -> Vec<f32> {
    let hidden = HIDDEN;
    let num_patches = (h_lat / 2) * (w_lat / 2);
    let rows = text_len + num_patches;

    // ---- pack: [text | video patches] -----------------------------------
    let patches = patchify(latent, h_lat, w_lat);
    let vproj: Vec<f32> = weights
        .video_patch_proj
        .forward(&patches, num_patches)
        .iter()
        .map(|&v| to_bf16(v))
        .collect();
    // `text_states` has already been through condition_proj (+ the token refiner).
    assert_eq!(text_states.len(), text_len * hidden, "text states must be [L, hidden]");
    let mut h = vec![0.0f32; rows * hidden];
    h[..text_len * hidden].copy_from_slice(text_states);
    h[text_len * hidden..].copy_from_slice(&vproj);

    // ---- positions and RoPE ---------------------------------------------
    let pos = pack_positions(text_len, h_lat, w_lat);
    let angles = rope_angles(&pos, &weights.inv_freq);
    let cos: Vec<f32> = angles.iter().map(|&a| to_bf16(a.cos())).collect();
    let sin: Vec<f32> = angles.iter().map(|&a| to_bf16(a.sin())).collect();

    // ---- modulation from the curve --------------------------------------
    let t_val = 1.0 - sigma.max(1e-6);
    let curve = sample_curve(&weights.curve_table, t_val);

    let segments: Vec<(usize, SegmentKind)> = (0..rows)
        .map(|i| (0usize, if i < text_len { SegmentKind::Text } else { SegmentKind::Video }))
        .collect();

    // ---- 50 blocks -------------------------------------------------------
    let layers = n_blocks.min(weights.blocks.len());
    for i in 0..layers {
        let (aw, ab) = &weights.block_adaln[i];
        let table = project_adaln(&curve, aw, ab, 3 * 6 * hidden);
        let modulation = Modulation { rows: &table, hidden };
        dit_block_forward(
            &mut h,
            rows,
            &weights.blocks[i],
            &modulation,
            &cos,
            &sin,
            &segments,
            eps,
        );
    }

    // ---- final layer on the video rows ----------------------------------
    let final_table =
        project_adaln(&curve, &weights.final_adaln_w, &weights.final_adaln_b, 2 * hidden);
    let shift = &final_table[..hidden];
    let scale = &final_table[hidden..];

    let mut head_in = vec![0.0f32; num_patches * hidden];
    for r in 0..num_patches {
        let src = &h[(text_len + r) * hidden..(text_len + r + 1) * hidden];
        let mut ss = 0.0f32;
        for &v in src {
            ss += v * v;
        }
        let inv = 1.0f32 / (ss / hidden as f32 + eps).sqrt();
        for c in 0..hidden {
            let normed = src[c] * inv * weights.final_norm[c];
            head_in[r * hidden + c] = to_bf16(normed * (1.0 + scale[c]) + shift[c]);
        }
    }

    // ---- PDD head bank ---------------------------------------------------
    let grid: Vec<f32> = (0..=PDD_STEPS).map(|k| pdd_sigma(k)).collect();
    let start = (0..=PDD_STEPS).min_by_key(|&k| ((grid[k] - sigma).abs() * 1e6) as i64).unwrap();
    let sigma_next = if step_index + 1 <= PDD_STEPS { grid[step_index + 1] } else { 0.0 };
    let stop = (0..=PDD_STEPS).min_by_key(|&k| ((grid[k] - sigma_next).abs() * 1e6) as i64).unwrap();
    let hw = pdd_head_weights(&grid, start, stop);
    let (fused_w, fused_b) = fuse_pdd_head(
        &weights.video_out_w,
        &weights.video_out_b,
        PDD_STEPS,
        VIDEO_PATCH_DIM,
        hidden,
        &hw,
    );

    let mut vel = vec![0.0f32; num_patches * VIDEO_PATCH_DIM];
    for r in 0..num_patches {
        let xr = &head_in[r * hidden..(r + 1) * hidden];
        for o in 0..VIDEO_PATCH_DIM {
            let wr = &fused_w[o * hidden..(o + 1) * hidden];
            let mut acc = 0.0f32;
            for c in 0..hidden {
                acc += xr[c] * wr[c];
            }
            vel[r * VIDEO_PATCH_DIM + o] = to_bf16(acc + fused_b[o]);
        }
    }

    let mut out = unpatchify(&vel, h_lat, w_lat);
    // The reference returns `-out`: the heads predict a negated velocity.
    for v in out.iter_mut() {
        *v = -*v;
    }
    out
}

/// Run the PDD schedule: from noise to x0.
///
/// `eval` receives `(x, sigma, step_index)` and must return the model's **velocity**
/// (already negated, as `image_forward` does). The sampler converts it to an x0 estimate
/// with `denoised = x - sigma * velocity` and applies Euler on the PDD grid.
pub fn sample_image<F>(x: Vec<f32>, eval: F) -> Vec<f32>
where
    F: FnMut(&[f32], f32, usize) -> Vec<f32>,
{
    sample_image_with_progress(x, eval, |_, _, _| {})
}

/// Borrow each clean-image prediction before the solver updates its state.
/// The callback receives the one-based step number, current sigma and planar x0.
pub fn sample_image_with_progress<F, P>(x: Vec<f32>, mut eval: F, mut on_step: P) -> Vec<f32>
where
    F: FnMut(&[f32], f32, usize) -> Vec<f32>,
    P: FnMut(usize, f32, &[f32]),
{
    use crate::schedule::{Forecast, Schedule};
    Schedule::new(PDD_STEPS, Forecast::Off).unwrap().sample(
        x,
        |x, step| eval(x, step.sigma, step.last_head),
        |report, denoised| on_step(report.step.number, report.step.sigma, denoised),
    )
}

/// The image model's fixed PDD sigma grid (checkpoint metadata `pdd_sigmas`).
pub fn pdd_sigma(k: usize) -> f32 {
    const GRID: [f32; PDD_STEPS + 1] = [
        1.0,
        0.9675236940383911,
        0.8875485062599182,
        0.75,
        0.5327739119529724,
        0.23200887441635132,
        0.0,
    ];
    GRID[k.min(PDD_STEPS)]
}

/// Number of curve table entries, re-exported for callers building the table.
pub const CURVE_TABLE_POINTS: usize = CURVE_POINTS;
/// Curve width, re-exported.
pub const CURVE_TABLE_WIDTH: usize = CURVE_WIDTH;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pdd_grid_matches_the_checkpoint_metadata() {
        assert_eq!(pdd_sigma(0), 1.0);
        assert!((pdd_sigma(2) - 0.8875485).abs() < 1e-6);
        assert_eq!(pdd_sigma(PDD_STEPS), 0.0);
    }
}





/// `step_index` is the last original PDD interval of the step, even on a shortened grid.
/// Streaming variant of [`image_forward`]: the caller supplies each block's weights on
/// demand, so a 19.5 GiB checkpoint never has to be resident in VRAM at once.
///
/// `block_at(i)` returns `(block, adaln_w, adaln_b)` for block `i`; `block` may be `None` when
/// a device `runner` executes the block, so the caller can skip loading the 400 MB payload.
/// The original contract: the returned weights are
/// dropped (and their device memory freed) before the next block is requested.
#[allow(clippy::too_many_arguments)]
pub fn image_forward_streaming<P>(
    latent: &[f32],
    h_lat: usize,
    w_lat: usize,
    text_states: &[f32],
    text_len: usize,
    sigma: f32,
    step_index: usize,
    weights: &ImageModelWeights,
    n_blocks: usize,
    block_at: P,
    runner: Option<&mut dyn FnMut(&mut [f32], usize, usize, &[f32], f32)>,
    eps: f32,
) -> Vec<f32>
where
    P: FnMut(usize) -> (Option<BlockWeights>, std::sync::Arc<(Vec<f32>, Vec<f32>)>),
{
    let layout = crate::reference::ImageLayout::new(&vec![1; text_len], &[], h_lat, w_lat, &weights.video_patch_proj).unwrap();
    image_forward_conditioned(latent,h_lat,w_lat,text_states,text_len,sigma,step_index,weights,n_blocks,block_at,runner,eps,&layout,None)
}

/// Backend for the small per-step projections around the main DiT blocks.
pub trait OutputDevice {
    fn project(&self, curve: &[f32], w: &[f32], b: &[f32]) -> Result<Vec<f32>, String>;
    #[allow(clippy::too_many_arguments)]
    fn output(&self, x: &[f32], norm: &[f32], affine: &[f32], w: &[f32], b: &[f32],
              factors: &[f32], eps: f32) -> Result<Vec<f32>, String>;
}

/// Shared by the normal and device-resident image sweeps. Keep the
/// absolute PDD head indices for shortened schedules and partial denoise.
pub struct ImageStep {
    pub curve: [f32; CURVE_WIDTH],
    pub reference: Option<[f32; CURVE_WIDTH]>,
    pub factors: Vec<f32>,
}
impl ImageStep {
    pub fn new(table: &[f32], sigma: f32, last_head: usize, pinned: bool) -> Self {
        let time = 1.0 - sigma.max(1e-6);
        let curve = sample_curve(table, time);
        let reference = pinned.then(|| sample_curve(table, time.max(crate::reference::VISUAL_TIME)));
        let grid: Vec<f32> = (0..=PDD_STEPS).map(pdd_sigma).collect();
        let nearest = |value: f32| (0..=PDD_STEPS)
            .min_by_key(|&k| ((grid[k] - value).abs() * 1e6) as i64).unwrap();
        let stop = nearest(pdd_sigma(last_head.saturating_add(1)));
        let start = nearest(sigma).min(stop.saturating_sub(1));
        Self { curve, reference, factors: pdd_head_weights(&grid, start, stop) }
    }
}

/// Pack [text and vision tokens | fixed reference latents | denoised target].
#[allow(clippy::too_many_arguments)]
pub fn image_forward_conditioned<P>(
    latent: &[f32],
    h_lat: usize,
    w_lat: usize,
    text_states: &[f32],
    text_len: usize,
    sigma: f32,
    step_index: usize,
    weights: &ImageModelWeights,
    n_blocks: usize,
    mut block_at: P,
    mut runner: Option<&mut dyn FnMut(&mut [f32], usize, usize, &[f32], f32)>,
    eps: f32,
    layout: &crate::reference::ImageLayout,
    device: Option<&dyn OutputDevice>,
) -> Vec<f32>
where
    P: FnMut(usize) -> (Option<BlockWeights>, std::sync::Arc<(Vec<f32>, Vec<f32>)>),
{
    let hidden = HIDDEN;
    let num_patches = (h_lat / 2) * (w_lat / 2);
    let target = layout.target_start;
    let rows = target + num_patches;
    assert_eq!(layout.positions.len(),rows);

    let patches = patchify(latent, h_lat, w_lat);
    // Reuse the projected target allocation. At 4096² a second FP32 copy
    // of the 16,384 x 5,376 rows would hold another 336 MiB on the host.
    let mut vproj = weights.video_patch_proj.forward(&patches, num_patches);
    for v in &mut vproj { *v = to_bf16(*v); }
    drop(patches);
    // `text_states` has already been through condition_proj (+ the token refiner).
    assert_eq!(text_states.len(), text_len * hidden, "text states must be [L, hidden]");
    let mut h = vec![0.0f32; rows * hidden];
    h[..text_len * hidden].copy_from_slice(text_states);
    h[text_len * hidden..target * hidden].copy_from_slice(&layout.context);
    h[target * hidden..].copy_from_slice(&vproj);
    drop(vproj);

    // Device runners upload the rotation table just once per render.
    let (cos, sin): (Vec<_>,Vec<_>) = if runner.is_none() {
        rope_angles(&layout.positions, &weights.inv_freq).into_iter()
            .map(|a| (to_bf16(a.cos()),to_bf16(a.sin()))).unzip()
    } else { (Vec::new(), Vec::new()) };

    let ImageStep { curve, reference: reference_curve, factors: hw } = ImageStep::new(
        &weights.curve_table, sigma, step_index, layout.pin_target || !layout.context.is_empty(),
    );
    let project = |curve: &[f32], w: &[f32], bias: &[f32]| match device {
        Some(d) => d.project(curve, w, bias).expect("device AdaLN failed"),
        None => project_adaln(curve, w, bias, bias.len()),
    };
    for i in 0..n_blocks {
        let (block, adaln) = block_at(i);
        let mut table = project(&curve, &adaln.0, &adaln.1);
        if let Some(ref_curve) = &reference_curve {
            // Only the visual slot is needed from the pinned timestep.
            let stride = 6 * hidden;
            table.extend(project(ref_curve, &adaln.0[..stride * CURVE_WIDTH], &adaln.1[..stride]));
        }
        if let Some(run) = runner.as_deref_mut() {
            // The caller runs the block elsewhere (e.g. on the GPU) and updates `h` in place.
            run(&mut h, rows, i, &table, eps);
        } else {
            let block = block.expect("the CPU path needs the block weights");
            let modulation = Modulation { rows: &table, hidden };
            dit_block_forward(&mut h, rows, &block, &modulation, &cos, &sin, &layout.segments, eps);
        }
    }

    let final_table = project(&curve, &weights.final_adaln_w, &weights.final_adaln_b);
    if let Some(d) = device {
        let vel = d.output(&h[target * hidden..], &weights.final_norm, &final_table,
            &weights.video_out_w, &weights.video_out_b, &hw, eps).expect("device PDD output failed");
        return unpatchify(&vel,h_lat,w_lat).into_iter().map(|v| -v).collect();
    }
    let shift = &final_table[..hidden];
    let scale = &final_table[hidden..];
    let mut head_in = vec![0.0f32; num_patches * hidden];
    for r in 0..num_patches {
        let src = &h[(target + r) * hidden..(target + r + 1) * hidden];
        let mut ss = 0.0f32;
        for &v in src {
            ss += v * v;
        }
        let inv = 1.0f32 / (ss / hidden as f32 + eps).sqrt();
        for c in 0..hidden {
            let normed = src[c] * inv * weights.final_norm[c];
            head_in[r * hidden + c] = to_bf16(normed * (1.0 + scale[c]) + shift[c]);
        }
    }

    let (fused_w, fused_b) = fuse_pdd_head(
        &weights.video_out_w, &weights.video_out_b, PDD_STEPS, VIDEO_PATCH_DIM, hidden, &hw,
    );

    let mut vel = vec![0.0f32; num_patches * VIDEO_PATCH_DIM];
    for r in 0..num_patches {
        let xr = &head_in[r * hidden..(r + 1) * hidden];
        for o in 0..VIDEO_PATCH_DIM {
            let wr = &fused_w[o * hidden..(o + 1) * hidden];
            let mut acc = 0.0f32;
            for c in 0..hidden {
                acc += xr[c] * wr[c];
            }
            vel[r * VIDEO_PATCH_DIM + o] = to_bf16(acc + fused_b[o]);
        }
    }

    let mut out = unpatchify(&vel, h_lat, w_lat);
    for v in out.iter_mut() {
        *v = -*v;
    }
    out
}






