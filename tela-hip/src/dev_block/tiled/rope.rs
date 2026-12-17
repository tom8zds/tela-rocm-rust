//! Fused video QKV split, Q/K RMSNorm and split-half RoPE. A projection
//! tile starts at local row zero, while all outputs and angles are global.
use super::*;

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum VideoRope {
    #[default]
    Split = 0,
    #[cfg(test)]
    Block = 1,
    Wave = 2,
    #[cfg(test)]
    Wave4 = 3,
}
impl VideoRope {
    #[cfg(test)]
    pub(crate) const ALL: [Self; 4] = [Self::Split, Self::Block, Self::Wave, Self::Wave4];
}

extern "C" {
    fn tela_video_split_rope(
        src: *const c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        qw: *const c_void,
        kw: *const c_void,
        co: *const f32,
        si: *const f32,
        eps: f32,
        rows: i32,
        mode: i32,
    ) -> i32;
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fused_tile(
    mode: VideoRope,
    src: &DeviceBuffer,
    local: usize,
    q: &mut DeviceBuffer,
    k: &mut DeviceBuffer,
    v: &mut DeviceBuffer,
    qw: &DeviceBuffer,
    kw: &DeviceBuffer,
    co: &DeviceBuffer,
    si: &DeviceBuffer,
    first: usize,
    rows: usize,
    eps: f32,
) -> Result<()> {
    if mode == VideoRope::Split
        || rows == 0
        || first.checked_add(rows).is_none_or(|end| end > 65535)
        || !eps.is_finite()
        || eps <= 0.
        || qw.bytes < HEAD_DIM * BF16
        || kw.bytes < HEAD_DIM * BF16
    {
        return Err("invalid video split/RoPE tile".into());
    }
    let src = offset(src, local, rows, QKV_DIM * BF16)?;
    let q = offset(q, first, rows, INNER * BF16)?;
    let k = offset(k, first, rows, INNER * BF16)?;
    let v = offset(v, first, rows, INNER * BF16)?;
    let co = offset(co, first, rows, ROT_DIM / 2 * F32)?.cast();
    let si = offset(si, first, rows, ROT_DIM / 2 * F32)?.cast();
    check(unsafe {
        tela_video_split_rope(
            src,
            q,
            k,
            v,
            qw.ptr,
            kw.ptr,
            co,
            si,
            eps,
            rows as i32,
            mode as i32,
        )
    })
}
