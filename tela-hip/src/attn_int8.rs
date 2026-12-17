//! Experimental ROCm 10.2 / gfx1100 dense attention for 128-channel DiT heads.
use crate::{hip_error, DeviceBuffer};
use std::ffi::{c_int, c_void};
use std::mem::size_of;

extern "C" {
    pub(crate) fn hip_attn_int8(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        rows: c_int,
        heads: c_int,
        scale: f32,
        scratch: *mut c_void,
        bytes: usize,
        stage: c_int,
        prepared: *mut c_void,
    ) -> c_int;
}

const DIM: usize = 128;

/// Three int8 tensors padded to 64 rows, Q/K row scales and K/V channel statistics.
pub fn workspace_bytes(rows: usize, heads: usize) -> Result<usize, String> {
    if !(1..=c_int::MAX as usize - 128).contains(&rows) || !(1..=65535).contains(&heads) {
        return Err(format!(
            "invalid int8 attention shape {rows} x {heads} x {DIM}"
        ));
    }
    let padded = rows.div_ceil(64) * 64;
    let bytes_per_head = 3 * padded * DIM + 2 * (padded + DIM) * size_of::<f32>();
    Ok(heads * bytes_per_head)
}

/// Enqueue unmasked attention on packed `[rows, heads, 128]` bf16 buffers.
#[allow(clippy::too_many_arguments)]
pub fn run(
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    out: &mut DeviceBuffer,
    scratch: &mut DeviceBuffer,
    rows: usize,
    heads: usize,
    scale: f32,
) -> Result<(), String> {
    enqueue(
        q, k, v, out.ptr, out.bytes, scratch, rows, heads, scale, false,
    )
}

/// Video path using the same packed values and softmax order. The first
/// tile barrier publishes V scales, subsequent barriers publish K scales.
#[allow(clippy::too_many_arguments)]
pub fn run_staged(
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    out: &mut DeviceBuffer,
    scratch: &mut DeviceBuffer,
    rows: usize,
    heads: usize,
    scale: f32,
) -> Result<(), String> {
    enqueue(
        q, k, v, out.ptr, out.bytes, scratch, rows, heads, scale, true,
    )
}

/// The statistics and packing launches consume all BF16 V rows before the
/// first output launch on this stream. The latter reads only packed data.
#[allow(clippy::too_many_arguments)]
pub(crate) fn replace_v(
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &mut DeviceBuffer,
    scratch: &mut DeviceBuffer,
    rows: usize,
    heads: usize,
    scale: f32,
    stage: bool,
) -> Result<(), String> {
    enqueue(q, k, v, v.ptr, v.bytes, scratch, rows, heads, scale, stage)
}

#[allow(clippy::too_many_arguments)]
fn enqueue(
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    out: *mut c_void,
    out_bytes: usize,
    scratch: &mut DeviceBuffer,
    rows: usize,
    heads: usize,
    scale: f32,
    stage: bool,
) -> Result<(), String> {
    let workspace = workspace_bytes(rows, heads)?;
    let tensor = rows * heads * DIM * size_of::<u16>();
    if scratch.bytes < workspace
        || [q.bytes, k.bytes, v.bytes, out_bytes]
            .iter()
            .any(|&n| n < tensor)
    {
        return Err(format!(
            "int8 attention requires {tensor} bytes per tensor and {workspace} bytes of scratch"
        ));
    }
    let rc = unsafe {
        hip_attn_int8(
            q.ptr,
            k.ptr,
            v.ptr,
            out,
            rows as c_int,
            heads as c_int,
            scale,
            scratch.ptr,
            scratch.bytes,
            i32::from(stage),
            std::ptr::null_mut(),
        )
    };
    match rc {
        0 => Ok(()),
        -2 => Err("invalid int8 attention dimensions or workspace".into()),
        _ => Err(format!("hip_attn_int8 failed: {}", hip_error(rc))),
    }
}
