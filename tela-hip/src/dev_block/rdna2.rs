//! Fixed H3 BTHD layout. Reuse the dead projection buffer through out_proj.
use super::{DeviceBuffer, HEADS, INNER};

pub(super) fn workspace_bytes(rows: usize) -> Result<usize, String> {
    // Bounds also keep every row*INNER index within signed 32 bits in HIP.
    if !(1..=65535).contains(&rows) {
        return Err("ck-rdna2 expects 1..65535 H3 rows".into());
    }
    // INT8 Q,K, FP16 V, BF16 K means, FP32 scales and input status.
    Ok(4 * rows * INNER + 2 * INNER + 4 * (HEADS * (rows.div_ceil(32) + rows.div_ceil(16)) + 1))
}

pub(super) fn run(
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    out: &mut DeviceBuffer,
    scratch: &mut DeviceBuffer,
    rows: usize,
) -> Result<(), String> {
    let need = workspace_bytes(rows)?;
    if scratch.bytes < need || [q, k, v, out].iter().any(|b| b.bytes < rows * INNER * 2) {
        return Err("short ck-rdna2 H3 BF16 tensor or workspace".into());
    }
    #[cfg(not(all(tela_gfx1030, target_os = "linux")))]
    return Err("ck-rdna2 requires Linux gfx1030".into());
    #[cfg(all(tela_gfx1030, target_os = "linux"))]
    {
        use std::ffi::c_void;
        extern "C" {
            fn hip_image_ck_rdna2(
                q: *const c_void,
                k: *const c_void,
                v: *const c_void,
                out: *mut c_void,
                rows: i32,
                scratch: *mut c_void,
                bytes: usize,
            ) -> i32;
        }
        // SAFETY: DeviceBuffer owns each allocation on this render thread.
        // Mutable borrows exclude aliases and all five extents were checked above.
        let rc = unsafe {
            hip_image_ck_rdna2(
                q.ptr,
                k.ptr,
                v.ptr,
                out.ptr,
                rows as i32,
                scratch.ptr,
                scratch.bytes,
            )
        };
        match rc {
            0 => Ok(()),
            -1 => Err("ck-rdna2 non-finite or out-of-range Q/K/V".into()),
            -2 => Err("ck-rdna2 HIP adapter exception".into()),
            _ => Err(format!("ck-rdna2: {}", crate::hip_error(rc))),
        }
    }
}

#[cfg(test)]
mod tests;
