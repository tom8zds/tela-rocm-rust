//! Fused image GEMM with the same INT32 sum and ordered FP32 rescaling as the
//! two-launch pipeline. The caller owns every device buffer across the launch.
use super::*;
use std::ffi::c_void;

extern "C" {
    fn hip_image_gemm_bf16(
        a: *const c_void,
        b: *const c_void,
        sx: *const c_void,
        sw: *const c_void,
        out: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
    ) -> i32;
}

pub(super) fn run(
    q: &DeviceBuffer,
    w: &GpuConvRotWeights,
    sx: &DeviceBuffer,
    out: &mut DeviceBuffer,
    rows: usize,
) -> Result<(), String> {
    let (n, k) = (w.n, w.k);
    if !(1..=65535).contains(&rows)
        || !(128..=65536).contains(&n)
        || n % 128 != 0
        || !(32..=65536).contains(&k)
        || k % 32 != 0
        || q.bytes < rows * k
        || w.codes.bytes < n * k
        || sx.bytes < rows * 4
        || w.scale_buf().bytes < n * 4
        || out.bytes < rows * n * 2
    {
        return Err("invalid fused image projection shape or buffer length".into());
    }
    let rc = unsafe {
        hip_image_gemm_bf16(
            q.ptr,
            w.codes_ptr(),
            sx.ptr,
            w.scale_buf().ptr,
            out.ptr,
            rows as i32,
            n as i32,
            k as i32,
        )
    };
    if rc != 0 {
        return Err(format!("fused image projection: {}", crate::hip_error(rc)));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;
    fn compare(rows: usize, n: usize, k: usize, repeats: usize, probe: bool) -> Result<(), String> {
        let padded = rows.next_multiple_of(64);
        let mut seed = 91827u32;
        let mut codes = |len: usize| {
            (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as i8
                })
                .collect::<Vec<_>>()
        };
        let q = DeviceBuffer::upload(&codes(padded * k))?;
        let sx = DeviceBuffer::upload(
            &(0..padded)
                .map(|i| ((i * 173) % 509) as f32 / 30030.)
                .collect::<Vec<_>>(),
        )?;
        let w = GpuConvRotWeights::upload(
            &codes(n * k),
            (0..n).map(|j| ((j * 31) % 157) as f32 / 10995.).collect(),
            n,
            k,
        )?;
        let acc = DeviceBuffer::new(padded * n * 4)?;
        let mut old = DeviceBuffer::new(padded * n * 2)?;
        let guard = vec![0x7fc1u16; (rows.next_multiple_of(128) + 1) * n];
        let mut new = DeviceBuffer::upload(&guard)?;
        let mut timing = [Vec::new(), Vec::new()];
        let mut events = [Vec::new(), Vec::new()];
        let timer = if probe {
            Some(crate::events::Events::<2>::new()?)
        } else {
            None
        };
        let warmup = if probe { 5 } else { 1 };
        for rep in 0..repeats + warmup {
            for mode in [rep % 2, 1 - rep % 2] {
                let start = Instant::now();
                if let Some(timer) = &timer {
                    timer.mark(0)?;
                }
                if mode == 0 {
                    // Same pipeline kernel, without a CPU fence in the event interval.
                    extern "C" {
                        fn hip_convrot_gemm_i8_pipeline_enqueue(
                            q: *const c_void,
                            codes: *const c_void,
                            acc: *mut c_void,
                            m: i32,
                            n: i32,
                            k: i32,
                        ) -> i32;
                    }
                    let rc = unsafe {
                        hip_convrot_gemm_i8_pipeline_enqueue(
                            q.ptr,
                            w.codes_ptr(),
                            acc.ptr,
                            padded as i32,
                            n as i32,
                            k as i32,
                        )
                    };
                    if rc != 0 {
                        return Err(crate::hip_error(rc));
                    }
                    if let Some(timer) = &timer {
                        timer.mark(1)?;
                    }
                    device_epilogue(&acc, &sx, w.scale_buf(), None, &mut old, padded, n)?;
                } else {
                    run(&q, &w, &sx, &mut new, rows)?;
                    if let Some(timer) = &timer {
                        timer.mark(1)?;
                    }
                }
                crate::try_device_wait()?;
                if rep >= warmup {
                    if let Some(timer) = &timer {
                        timer.finish()?;
                        let elapsed = timer.ms(0, 1)?;
                        if elapsed == 0. {
                            return Err("zero GEMM interval".into());
                        }
                        events[mode].push(elapsed);
                    }
                    timing[mode].push(start.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
        let mut expect = vec![0u16; rows * n];
        old.download(&mut expect)?;
        let mut got = vec![0u16; guard.len()];
        new.download(&mut got)?;
        if let Some(i) = expect
            .iter()
            .zip(&got)
            .position(|(a, b)| a != b || *a & 0x7f80 == 0x7f80)
        {
            return Err(format!(
                "fused GEMM {rows}x{n}x{k} at {i}: {:04x} vs {:04x}",
                expect[i], got[i]
            ));
        }
        assert!(
            got[rows * n..] == guard[rows * n..],
            "changed tail for {rows}x{n}x{k}"
        );
        if probe {
            let ops = 2u64 * rows as u64 * n as u64 * k as u64;
            for (mode, times) in ["pipeline-int32", "fused-bf16"].iter().zip(&events) {
                let ms = crate::events::stats(times);
                let tops = ops as f64 / ms["median"].as_f64().unwrap() / 1e9;
                println!(
                    "TPES_GEMM_V02 {}",
                    serde_json::json!({"schema_version":"0.2","mode":mode,
                    "input":"synthetic-int8","timing":"hip_events","warmup":warmup,"runs":repeats,
                    "rows":rows,"pipeline_padded_rows":padded,"n":n,"k":k,"useful_ops":ops,
                    "kernel_ms":ms,"effective_tops":tops,"output_exact":true,"tail_guard":true})
                );
            }
        } else if repeats != 0 {
            let [a, b] = timing.map(|mut t| {
                t.sort_by(f64::total_cmp);
                t[t.len() / 2]
            });
            eprintln!("image projection rows={rows} n={n} k={k} pipeline_ms={a:.3} fused_ms={b:.3} gain={:.3} exact={} guard_ok",a/b,expect.len());
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires an idle gfx1100 GPU"]
    fn image_fused_parity() -> Result<(), String> {
        crate::select_device(0)?;
        for m in [1, 15, 16, 17, 63, 64, 65, 127, 128, 129, 257] {
            compare(m, 256, 96, 0, false)?;
        }
        for (n, k) in [
            (QKV_DIM, HIDDEN),
            (HIDDEN, INNER),
            (2 * FFN, HIDDEN),
            (HIDDEN, FFN),
        ] {
            compare(2255, n, k, 5, false)?;
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires idle gfx1100 and TPES_ROWS from the image profile"]
    fn actual_projection_rows() -> Result<(), String> {
        crate::select_device(0)?;
        let raw = std::env::var("TPES_ROWS").map_err(|_| "expected TPES_ROWS")?;
        for size in raw.split(',') {
            let m = size
                .trim()
                .parse::<usize>()
                .map_err(|_| "invalid row count")?;
            if !(1..=4608).contains(&m) {
                return Err("untiled diagnostic supports up to 4608 rows".into());
            }
            for (n, k) in [
                (QKV_DIM, HIDDEN),
                (HIDDEN, INNER),
                (2 * FFN, HIDDEN),
                (HIDDEN, FFN),
            ] {
                compare(m, n, k, 20, true)?;
            }
        }
        Ok(())
    }
}
