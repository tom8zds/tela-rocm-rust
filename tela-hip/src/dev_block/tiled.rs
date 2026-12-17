//! Only row-independent operations are tiled. Attention always consumes the
//! complete Q, K and V with the original positions and modality indices.
use super::*;
use std::{ffi::c_void, time::Instant};
type Result<T> = std::result::Result<T, String>;
fn check(rc: i32) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(crate::hip_error(rc))
    }
}

// Byte offset into live device rows. The owning DeviceBuffer outlives every
// launch, and the offsets are only passed to functions on the same stream.
fn offset(b: &DeviceBuffer, start: usize, count: usize, stride: usize) -> Result<*mut c_void> {
    if stride == 0
        || start
            .checked_add(count)
            .is_none_or(|end| end > b.bytes / stride)
    {
        return Err("DiT tile exceeds device buffer".into());
    }
    Ok(unsafe { b.ptr.cast::<u8>().add(start * stride).cast() })
}

mod rope;
pub(crate) use rope::VideoRope;
#[cfg(test)]
mod rope_tests;

#[cfg(test)]
mod norm_tests;

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VideoNorm {
    Copy,
    Direct,
    Cached,
    Fused,
}

#[cfg(test)]
impl VideoNorm {
    pub(crate) const ALL: [Self; 4] = [Self::Copy, Self::Direct, Self::Cached, Self::Fused];
}

extern "C" {
    #[cfg(test)]
    fn tela_video_norm_cached(
        hidden: *mut c_void,
        dst: *mut c_void,
        branch: *const c_void,
        gate: *const f32,
        weight: *const c_void,
        shift: *const f32,
        scale: *const f32,
        slots: *const i32,
        rows: i32,
        eps: f32,
    ) -> i32;
    fn hip_image_norm_into(
        h: *mut c_void,
        dst: *mut c_void,
        eps: f32,
        weight: *const c_void,
        shift: *const f32,
        scale: *const f32,
        rows: i32,
        cols: i32,
        slots: *const i32,
    ) -> i32;
}

#[allow(clippy::too_many_arguments)]
fn normalize(
    s: &mut DevBlockScratch,
    hidden: *mut c_void,
    slots: *const i32,
    rows: usize,
    eps: f32,
    weight: &DeviceBuffer,
    shift: &DeviceBuffer,
    scale: &DeviceBuffer,
    phase: usize,
    residual_gate: Option<&DeviceBuffer>,
) -> Result<()> {
    let clock = s.trace_phases;
    let direct = s.direct_tiles;
    #[cfg(test)]
    let direct = direct || s.video_norm == VideoNorm::Direct;
    // When present, the attention output projection is in K. The hidden
    // state must contain the BF16 residual even when norm2 writes elsewhere.
    #[cfg(test)]
    let fuse = s.video_norm == VideoNorm::Fused;
    #[cfg(not(test))]
    let fuse = false;
    if let Some(gate) = residual_gate.filter(|_| !fuse) {
        let t = clock.then(Instant::now);
        check(unsafe {
            crate::hip_gated_residual(
                hidden,
                s.k.ptr,
                gate.ptr.cast(),
                rows as i32,
                HIDDEN as i32,
                slots,
            )
        })?;
        mark_device(10, t)?;
    }
    #[cfg(test)]
    if matches!(s.video_norm, VideoNorm::Cached | VideoNorm::Fused) {
        let (branch, gate) = match residual_gate.filter(|_| fuse) {
            Some(gate) => (s.k.ptr.cast_const(), gate.ptr.cast::<f32>().cast_const()),
            None => (std::ptr::null(), std::ptr::null()),
        };
        return check(unsafe {
            tela_video_norm_cached(
                hidden,
                s.normed.ptr,
                branch,
                gate,
                weight.ptr,
                shift.ptr.cast(),
                scale.ptr.cast(),
                slots,
                rows as i32,
                eps,
            )
        });
    }
    if !direct {
        let t = clock.then(Instant::now);
        check(unsafe { crate::hip_copy_bf16(hidden, s.normed.ptr, (rows * HIDDEN) as i64) })?;
        mark_device(11, t)?;
    }
    let t = clock.then(Instant::now);
    check(unsafe {
        if direct {
            hip_image_norm_into(
                hidden,
                s.normed.ptr,
                eps,
                weight.ptr,
                shift.ptr.cast(),
                scale.ptr.cast(),
                rows as i32,
                HIDDEN as i32,
                slots,
            )
        } else {
            crate::hip_ada_norm(
                s.normed.ptr,
                std::ptr::null(),
                std::ptr::null(),
                eps,
                weight.ptr,
                shift.ptr.cast(),
                scale.ptr.cast(),
                rows as i32,
                HIDDEN as i32,
                slots,
            )
        }
    })?;
    mark_device(phase, t)
}

/// A single projection tile supplies Q, K and V. All three outputs and
/// the angle tables use the same global row offset, even for a short tail.
pub(super) fn fused_qkv(
    s: &mut DevBlockScratch,
    norms: &BlockNorms,
    cos: &DeviceBuffer,
    sin: &DeviceBuffer,
    first: usize,
    rows: usize,
    eps: f32,
) -> Result<()> {
    rope::fused_tile(
        s.video_rope,
        &s.qkv,
        0,
        &mut s.q,
        &mut s.k,
        &mut s.v,
        &norms.q_norm,
        &norms.k_norm,
        cos,
        sin,
        first,
        rows,
        eps,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn forward(
    h: &mut DeviceBuffer,
    w: &ProjectionSet<'_>,
    norms: &BlockNorms,
    s: &mut DevBlockScratch,
    mods: &BlockModulation,
    indices: &DeviceBuffer,
    cos: &DeviceBuffer,
    sin: &DeviceBuffer,
    hadamard: Option<&DeviceBuffer>,
    eps: f32,
    total: Option<Instant>,
) -> Result<()> {
    let clock = s.trace_phases;
    let rows = s.rows;
    let queued = s.direct_tiles && s.kernels.fused_projection && !clock;
    let tile = s.normed.bytes / (HIDDEN * BF16);
    let slices = || {
        (0..rows)
            .step_by(tile)
            .map(|start| (start, (rows - start).min(tile)))
    };
    for (start, count) in slices() {
        let hidden = offset(h, start, count, HIDDEN * BF16)?;
        let slots = offset(indices, start, count, 4)?.cast::<i32>();
        normalize(
            s,
            hidden,
            slots,
            count,
            eps,
            &norms.norm1,
            &mods.shift1,
            &mods.scale1,
            1,
            None,
        )?;
        let t = clock.then(Instant::now);
        w.apply_rows(
            0,
            &s.normed,
            &mut s.qkv,
            &mut s.q_i8,
            &mut s.xr,
            &mut s.sx,
            &mut s.acc,
            count,
            hadamard,
            s.kernels,
            0,
            queued,
        )?;
        mark_device(2, t)?;
        let t = clock.then(Instant::now);
        if s.video_rope != VideoRope::Split {
            fused_qkv(s, norms, cos, sin, start, count, eps)?;
            mark_device(9, t)?;
            continue;
        }
        let q = offset(&s.q, start, count, INNER * BF16)?;
        let k = offset(&s.k, start, count, INNER * BF16)?;
        let v = offset(&s.v, start, count, INNER * BF16)?;
        check(unsafe { crate::hip_split3(s.qkv.ptr, q, k, v, count as i32, INNER as i32) })?;
        mark_device(9, t)?;
    }
    if s.video_rope == VideoRope::Split {
        // Keep the full position tables and global row numbering for RoPE.
        let t = clock.then(Instant::now);
        device_qk_norm_rope(&mut s.q, &norms.q_norm, cos, sin, eps, rows, HEADS, ROT_DIM)?;
        device_qk_norm_rope(&mut s.k, &norms.k_norm, cos, sin, eps, rows, HEADS, ROT_DIM)?;
        mark_device(9, t)?;
    }
    // The full-size kernel probe consumes the actual post-RoPE operands.
    // Production builds always continue through attention and both residuals.
    #[cfg(test)]
    if s.capture_video_attention {
        return Ok(());
    }
    s.attend()?;
    // Now Q and K are dead and can hold the chunk's activation and branch.
    for (start, count) in slices() {
        let hidden = offset(h, start, count, HIDDEN * BF16)?;
        let slots = offset(indices, start, count, 4)?.cast::<i32>();
        let t = clock.then(Instant::now);
        let attn = s.attn.as_ref().unwrap_or(&s.v);
        let (input, first) = if !s.direct_tiles && matches!(w, ProjectionSet::Int8(_)) {
            let input = offset(attn, start, count, INNER * BF16)?;
            check(unsafe { crate::hip_copy_bf16(input, s.q.ptr, (count * INNER) as i64) })?;
            (&s.q, 0)
        } else {
            (attn, start)
        };
        w.apply_rows(
            1,
            input,
            &mut s.k,
            &mut s.q_i8,
            &mut s.xr,
            &mut s.sx,
            &mut s.acc,
            count,
            hadamard,
            s.kernels,
            first,
            queued,
        )?;
        mark_device(4, t)?;
        normalize(
            s,
            hidden,
            slots,
            count,
            eps,
            &norms.norm2,
            &mods.shift2,
            &mods.scale2,
            5,
            Some(&mods.gate1),
        )?;
        let t = clock.then(Instant::now);
        w.apply_rows(
            2,
            &s.normed,
            &mut s.qkv,
            &mut s.q_i8,
            &mut s.xr,
            &mut s.sx,
            &mut s.acc,
            count,
            hadamard,
            s.kernels,
            0,
            queued,
        )?;
        mark_device(6, t)?;
        let t = clock.then(Instant::now);
        packed_swiglu(&s.qkv, &mut s.q, count)?;
        mark_device(7, t)?;
        let t = clock.then(Instant::now);
        w.apply_rows(
            3,
            &s.q,
            &mut s.k,
            &mut s.q_i8,
            &mut s.xr,
            &mut s.sx,
            &mut s.acc,
            count,
            hadamard,
            s.kernels,
            0,
            queued,
        )?;
        mark_device(8, t)?;
        let t = clock.then(Instant::now);
        check(unsafe {
            crate::hip_gated_residual(
                hidden,
                s.k.ptr,
                mods.gate2.ptr.cast(),
                count as i32,
                HIDDEN as i32,
                slots,
            )
        })?;
        mark_device(10, t)?;
    }
    // The caller can replace a cache bypass or overwrite the modulation
    // table at the next block. Drain the image queue before that boundary.
    if queued {
        crate::try_device_wait()?;
    }
    mark(12, total);
    Ok(())
}
