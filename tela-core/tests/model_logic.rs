//! Pure-logic checks for the image model's packing and PDD head selection.
//!
//! These need no checkpoint, so they run everywhere.

use tela_core::model::{
    fuse_pdd_head, pack_positions, patchify, pdd_head_weights, simple_sigmas, unpatchify,
    LATENT_CHANNELS, VIDEO_PATCH_DIM,
};

#[test]
fn patchify_roundtrips() {
    let (h, w) = (8usize, 8usize);
    let latent: Vec<f32> = (0..LATENT_CHANNELS * h * w).map(|i| i as f32 * 0.01).collect();
    let rows = patchify(&latent, h, w);
    assert_eq!(rows.len(), (h / 2) * (w / 2) * VIDEO_PATCH_DIM);
    let back = unpatchify(&rows, h, w);
    assert_eq!(back, latent);
}

#[test]
fn positions_put_text_on_the_time_axis() {
    let pos = pack_positions(3, 8, 8);
    assert_eq!(pos.len(), 3 + 16);
    for (i, p) in pos.iter().take(3).enumerate() {
        assert_eq!(p[0], i as f32);
        assert_eq!(p[1], 0.0);
        assert_eq!(p[2], 0.0);
    }
    // Video rows start at t = text_len (ComfyUI `PackedLayout`: cursor = text_len when
    // there are no reference blocks), and y/x spread over the patch grid.
    for p in pos.iter().skip(3) {
        assert_eq!(p[0], 3.0);
        assert!(p[1].abs() <= 32.0 && p[2].abs() <= 32.0, "{p:?}");
    }
}

#[test]
fn pdd_first_step_uses_the_base_head_only() {
    let grid = [1.0f32, 0.9, 0.7, 0.5, 0.3, 0.1, 0.0];
    let w = pdd_head_weights(&grid, 0, 1);
    assert_eq!(w.iter().filter(|&&v| v != 0.0).count(), 0, "step 0 is head 0 alone");
}

#[test]
fn pdd_later_steps_add_exactly_one_offset() {
    let grid = [1.0f32, 0.9, 0.7, 0.5, 0.3, 0.1, 0.0];
    for i in 1..6 {
        let w = pdd_head_weights(&grid, i, i + 1);
        assert!((w[i] - 1.0).abs() < 1e-6, "step {i} should be head0 + head{i}, got {w:?}");
        for (k, v) in w.iter().enumerate() {
            if k != i {
                assert_eq!(*v, 0.0);
            }
        }
    }
}

#[test]
fn fusing_the_head_bank_is_affine_in_the_weights() {
    let (out_dim, in_dim, steps) = (2usize, 3usize, 3usize);
    let w: Vec<f32> = (0..steps * out_dim * in_dim).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..steps * out_dim).map(|i| i as f32).collect();
    // Only head 0.
    let (fw, fb) = fuse_pdd_head(&w, &b, steps, out_dim, in_dim, &[0.0, 0.0, 0.0]);
    assert_eq!(fw, w[..out_dim * in_dim].to_vec());
    assert_eq!(fb, b[..out_dim].to_vec());
    // head0 + 0.5 * head2
    let (fw, _) = fuse_pdd_head(&w, &b, steps, out_dim, in_dim, &[0.0, 0.0, 0.5]);
    let base = 2 * out_dim * in_dim;
    for i in 0..out_dim * in_dim {
        assert!((fw[i] - (w[i] + 0.5 * w[base + i])).abs() < 1e-6);
    }
}

#[test]
fn simple_sigmas_starts_high_and_ends_at_zero() {
    let s = simple_sigmas(6, 12.0, 1000);
    assert_eq!(s.len(), 7);
    assert!((s[0] - 1.0).abs() < 1e-6, "got {}", s[0]);
    assert_eq!(*s.last().unwrap(), 0.0);
    for w in s.windows(2) {
        assert!(w[0] >= w[1], "sigmas must be non-increasing: {s:?}");
    }
}


