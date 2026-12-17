//! Opt-in dense gfx1100 WMMA for BF16 image and video heads. Only V needs transposing.
use crate::{hip_error, DeviceBuffer};
use std::ffi::c_void;

extern "C" {
    pub(crate) fn hip_attn_bf16(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        rows: i32,
        heads: i32,
        scale: f32,
        scratch: *mut c_void,
        bytes: usize,
        mode: i32,
        prepared: *mut c_void,
    ) -> i32;
}

#[repr(i32)]
#[derive(Clone, Copy)]
enum Mode {
    Plain = 0,
    Compensated = 1,
    Prefetch = 2,
    #[cfg(test)]
    Local = 3,
}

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
    dispatch(
        q,
        k,
        v,
        out.ptr,
        out.bytes,
        scratch,
        rows,
        heads,
        scale,
        Mode::Plain,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prefetch(
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    out: &mut DeviceBuffer,
    scratch: &mut DeviceBuffer,
    rows: usize,
    heads: usize,
    scale: f32,
) -> Result<(), String> {
    dispatch(
        q,
        k,
        v,
        out.ptr,
        out.bytes,
        scratch,
        rows,
        heads,
        scale,
        Mode::Prefetch,
    )
}

/// Include a second BF16 product for the signed FP32 probability residual.
#[allow(clippy::too_many_arguments)]
pub fn run_compensated(
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    out: &mut DeviceBuffer,
    scratch: &mut DeviceBuffer,
    rows: usize,
    heads: usize,
    scale: f32,
) -> Result<(), String> {
    dispatch(
        q,
        k,
        v,
        out.ptr,
        out.bytes,
        scratch,
        rows,
        heads,
        scale,
        Mode::Compensated,
    )
}

/// The video block keeps packed V in the dead QKV workspace and can use
/// the complete original V allocation as the result, including query tails.
#[allow(clippy::too_many_arguments)]
pub(crate) fn video_replace_v(
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &mut DeviceBuffer,
    scratch: &mut DeviceBuffer,
    rows: usize,
    heads: usize,
    scale: f32,
    prefetch: bool,
) -> Result<(), String> {
    dispatch(
        q,
        k,
        v,
        v.ptr,
        v.bytes,
        scratch,
        rows,
        heads,
        scale,
        if prefetch {
            Mode::Prefetch
        } else {
            Mode::Plain
        },
    )
}

/// On the default stream transpose_v consumes all V rows before any
/// attention workgroup writes output. Every attention launch only reads VT.
#[allow(clippy::too_many_arguments)]
pub(crate) fn replace_v(
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &mut DeviceBuffer,
    scratch: &mut DeviceBuffer,
    rows: usize,
    heads: usize,
    scale: f32,
    compensate: bool,
) -> Result<(), String> {
    dispatch(
        q,
        k,
        v,
        v.ptr,
        v.bytes,
        scratch,
        rows,
        heads,
        scale,
        if compensate {
            Mode::Compensated
        } else {
            Mode::Plain
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch(
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    out: *mut c_void,
    out_bytes: usize,
    scratch: &mut DeviceBuffer,
    rows: usize,
    heads: usize,
    scale: f32,
    mode: Mode,
) -> Result<(), String> {
    if !(1..=65535).contains(&rows) || !(1..=65535).contains(&heads) || !scale.is_finite() {
        return Err("invalid BF16 WMMA attention shape or scale".into());
    }
    let stride = heads * 128 * 2;
    if [q.bytes, k.bytes, v.bytes, out_bytes]
        .iter()
        .any(|&b| b < rows * stride)
        || scratch.bytes < rows.div_ceil(32) * 32 * stride
    {
        return Err("insufficient BF16 WMMA attention workspace or tensor".into());
    }
    let rc = unsafe {
        hip_attn_bf16(
            q.ptr,
            k.ptr,
            v.ptr,
            out,
            rows as i32,
            heads as i32,
            scale,
            scratch.ptr,
            scratch.bytes,
            mode as i32,
            std::ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(format!("hip_attn_bf16 failed: {}", hip_error(rc)));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "C" {
        fn hip_attn_bf16_chunked(
            q: *const c_void,
            k: *const c_void,
            v: *const c_void,
            out: *mut c_void,
            rows: i32,
            heads: i32,
            scale: f32,
            scratch: *mut c_void,
            bytes: usize,
            mode: i32,
            prepared: *mut c_void,
            queries: i32,
        ) -> i32;
    }

    fn verify_video_outputs(
        outputs: &[DeviceBuffer; 2],
        n: usize,
        rows: usize,
    ) -> Result<(), String> {
        let mut left = vec![0u16; (n + 256).min(1 << 20)];
        let mut right = left.clone();
        for base in (0..n + 256).step_by(left.len()) {
            let count = left.len().min(n + 256 - base);
            outputs[0].download_at(base * 2, &mut left[..count])?;
            outputs[1].download_at(base * 2, &mut right[..count])?;
            for j in 0..count {
                if left[j] != right[j]
                    || if base + j < n {
                        left[j] & 0x7f80 == 0x7f80
                    } else {
                        left[j] != 0x7fc1
                    }
                {
                    return Err(format!(
                        "attention mismatch/guard rows={rows} at {} {:04x} vs {:04x}",
                        base + j,
                        left[j],
                        right[j]
                    ));
                }
            }
        }
        Ok(())
    }

    /// Synthetic BF16 inputs isolate dense attention, including V packing,
    /// from projections, checkpoint reads, and the synchronized block trace.
    #[test]
    #[ignore = "requires idle gfx1100, no model or text encoder"]
    fn video_prefetch() -> Result<(), String> {
        compare_video([Mode::Plain, Mode::Prefetch], "TPES_VIDEO_ATTN")
    }
    #[test]
    #[ignore = "requires idle gfx1100, no model or text encoder"]
    fn video_local_fence() -> Result<(), String> {
        compare_video([Mode::Prefetch, Mode::Local], "TPES_VIDEO_FENCE")
    }
    fn compare_video(modes: [Mode; 2], label: &str) -> Result<(), String> {
        use crate::events::{stats, Events};
        if std::env::var_os("TELA_BLOCK_TRACE").is_some() {
            return Err("unset TELA_BLOCK_TRACE for timing".into());
        }
        crate::select_device(0)?;
        let timer = Events::<2>::new()?;
        let mut seed = 7631u32;
        for rows in [
            1usize, 15, 16, 17, 31, 32, 33, 127, 128, 129, 2047, 2049, 4097, 16385, 930, 35337,
        ] {
            let timed = rows == 35337;
            let heads = if timed { 56 } else { 2 };
            let n = rows * heads * 128;
            let mut input = || {
                let host: Vec<_> = (0..n)
                    .map(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        (tela_core::to_bf16(((seed >> 16) as f32 - 32768.) / 16384.).to_bits()
                            >> 16) as u16
                    })
                    .collect();
                DeviceBuffer::upload(&host)
            };
            let (q, k, v) = (input()?, input()?, input()?);
            let mut scratch = DeviceBuffer::new(rows.next_multiple_of(32) * heads * 128 * 2)?;
            let poison = vec![0x7fc1u16; n + 256];
            let mut outputs = [
                DeviceBuffer::upload(&poison)?,
                DeviceBuffer::upload(&poison)?,
            ];
            drop(poison);
            let mut elapsed: [Vec<f64>; 2] = Default::default();
            let (warmup, runs) = if timed { (5, 20) } else { (0, 1) };
            for rep in 0..warmup + runs {
                for i in [rep % 2, 1 - rep % 2] {
                    timer.mark(0)?;
                    dispatch(
                        &q,
                        &k,
                        &v,
                        outputs[i].ptr,
                        outputs[i].bytes,
                        &mut scratch,
                        rows,
                        heads,
                        1. / 128f32.sqrt(),
                        modes[i],
                    )?;
                    timer.mark(1)?;
                    timer.finish()?;
                    if timed && rep >= warmup {
                        elapsed[i].push(timer.ms(0, 1)?);
                    }
                }
                if rep == 0 || rep + 1 == warmup + runs {
                    verify_video_outputs(&outputs, n, rows)?;
                }
            }
            // Separately check in-place operation with the exact same input.
            // Keep the copy and all guard reads outside the timing interval.
            crate::device_copy(&v, &mut outputs[1], n)?;
            let out = outputs[1].ptr;
            dispatch(
                &q,
                &k,
                &outputs[1],
                out,
                outputs[1].bytes,
                &mut scratch,
                rows,
                heads,
                1. / 128f32.sqrt(),
                modes[1],
            )?;
            verify_video_outputs(&outputs, n, rows)?;
            if timed {
                eprintln!(
                    "{label} {}",
                    serde_json::json!({"rows":rows,"heads":heads,"exact":true,"warmup":warmup,"runs":runs,"elements":n,"in_place_exact":true,"baseline_ms":stats(&elapsed[0]),"candidate_ms":stats(&elapsed[1]),"modes":[modes[0] as i32,modes[1] as i32]})
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires idle gfx1100, no model or images"]
    fn poster_global_attention_query_batches() -> Result<(), String> {
        crate::select_device(0)?;
        let mut seed = 421u32;
        for rows in [8119usize, 16466, 18232] {
            // Two heads detect accidental cross-head offsets in addition to
            // the query tail. A nonuniform input exercises online softmax.
            let heads = 2usize;
            let n = rows * heads * 128;
            let mut input = || {
                let src = (0..n)
                    .map(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        (tela_core::to_bf16(((seed >> 16) as f32 - 32768.) / 16384.).to_bits()
                            >> 16) as u16
                    })
                    .collect::<Vec<_>>();
                DeviceBuffer::upload(&src)
            };
            let (q, k, v) = (input()?, input()?, input()?);
            let scratch = DeviceBuffer::new(rows.next_multiple_of(32) * heads * 128 * 2)?;
            let mut expected = Vec::new();
            for queries in [2048, 4096] {
                let mut bits = vec![0x7fc1u16; n + 256];
                let out = DeviceBuffer::upload(&bits)?;
                let rc = unsafe {
                    hip_attn_bf16_chunked(
                        q.ptr,
                        k.ptr,
                        v.ptr,
                        out.ptr,
                        rows as i32,
                        heads as i32,
                        1. / 128f32.sqrt(),
                        scratch.ptr,
                        scratch.bytes,
                        0,
                        std::ptr::null_mut(),
                        queries,
                    )
                };
                if rc != 0 {
                    return Err(hip_error(rc));
                }
                out.download(&mut bits)?;
                assert!(bits[..n].iter().all(|x| x & 0x7f80 != 0x7f80));
                assert!(bits[n..].iter().all(|&x| x == 0x7fc1));
                if expected.is_empty() {
                    expected = bits;
                } else if let Some(i) = bits.iter().zip(&expected).position(|(a, b)| a != b) {
                    return Err(format!(
                        "query batch mismatch at row {} of {rows}",
                        i / (heads * 128)
                    ));
                }
            }
            eprintln!("query batches 2048/4096 rows={rows} heads={heads} exact={n}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires idle gfx1100, no model or images"]
    fn poster_global_attention() -> Result<(), String> {
        crate::select_device(0)?;
        let bits = |v: f32| (tela_core::to_bf16(v).to_bits() >> 16) as u16;
        for rows in [16383usize, 16384, 16385, 16466, 16530, 18232] {
            let n = rows * 128;
            let mut q = vec![0u16; n];
            let mut k = vec![0u16; n];
            let mut v = vec![0u16; n];
            // Each query selects one of four distant rows. A score of 128
            // suppresses all others below the BF16 rounding threshold.
            let anchors = [66, 86, 146, rows - 1];
            for r in 0..rows {
                q[128 * r + r % 4] = bits(16.);
            }
            for (i, r) in anchors.into_iter().enumerate() {
                k[128 * r + i] = bits(8.);
                for d in 0..128 {
                    v[128 * r + d] = bits((i * 32 + d % 31 + 1) as f32);
                }
            }
            let q = DeviceBuffer::upload(&q)?;
            let k = DeviceBuffer::upload(&k)?;
            let mut scratch = DeviceBuffer::new(rows.next_multiple_of(32) * 128 * 2)?;
            let mut out = DeviceBuffer::new(n * 2)?;
            let mut data = vec![0u16; n];
            for reuse in [false, true] {
                let mut input = DeviceBuffer::upload(&v)?;
                if reuse {
                    replace_v(&q, &k, &mut input, &mut scratch, rows, 1, 1., false)?;
                    input.download(&mut data)?;
                } else {
                    run(&q, &k, &input, &mut out, &mut scratch, rows, 1, 1.)?;
                    out.download(&mut data)?;
                }
                for (r, row) in data.chunks_exact(128).enumerate() {
                    let source = anchors[r % 4] * 128;
                    assert!(
                        row == &v[source..source + 128],
                        "lost global key at {r}/{rows} reuse={reuse}"
                    );
                }
            }
        }
        Ok(())
    }
}
