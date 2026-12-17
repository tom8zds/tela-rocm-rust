//! TPES copy probes. Use explicit HIP endpoints to bypass production pinned
//! staging only for the raw copy cases. Do not time allocation or verification.
use crate::{
    device_copy,
    events::{stats, Events},
    hip_error, raw_hip_memcpy, DeviceBuffer, HipMemcpyKind, PinnedBuffer,
};
use serde_json::{json, Value};
use std::{ffi::c_void, time::Instant};

const MODES: [(&str, &str); 6] = [
    ("SYS-04", "pageable_h2d"),
    ("SYS-05", "pinned_h2d"),
    ("SYS-06", "pinned_d2h"),
    ("SYS-07", "hip_memcpy_d2d"),
    ("MEM-03", "hip_copy_bf16"),
    ("STAGED", "production_write_at"),
];

fn payload(index: usize, bytes: usize) -> usize {
    if MODES[index].0 == "MEM-03" {
        2 * bytes
    } else {
        bytes
    }
}
fn summary(samples: &[f64], bytes: usize) -> Value {
    let ms = stats(samples);
    let gbps = bytes as f64 / ms["median"].as_f64().unwrap() / 1_000_000.;
    json!({"ms":ms,"gb_per_s":gbps})
}

fn case(index: usize, bytes: usize, wall: &[f64], event: &[f64]) -> Value {
    let (id, name) = MODES[index];
    let effective = payload(index, bytes);
    // HIP events do not bracket every host operation. Never turn a partial
    // interval into a transfer rate for pageable or explicitly staged copies.
    let device_only = !matches!(id, "SYS-04" | "STAGED");
    let hip = if device_only {
        summary(event, effective)
    } else {
        json!({"ms":stats(event),"gb_per_s":null,"reason":"host work outside device interval"})
    };
    json!({"id":id,"path":name,"effective_bytes":effective,"wall":summary(wall,effective),
        "hip_interval":hip,"verified":true})
}

pub fn run(ordinal: i32, mib: usize) -> Result<Value, String> {
    if !(4..=1024).contains(&mib) || ordinal < 0 {
        return Err("expected a non-negative device and --mib 4..1024".into());
    }
    let d = crate::visible_devices()?
        .into_iter()
        .find(|d| d.ordinal == ordinal)
        .ok_or("no such HIP device")?;
    crate::select_device(ordinal)?;
    let bytes = mib << 20;
    let page: Vec<_> = (0..bytes)
        .map(|i| ((i.wrapping_mul(131) ^ (i >> 15) ^ (i >> 23)) & 255) as u8)
        .collect();
    let mut pinned = PinnedBuffer::new(bytes)?;
    pinned.as_mut_slice().copy_from_slice(&page);
    let mut receive = PinnedBuffer::new(bytes)?;
    let src = DeviceBuffer::new(bytes)?;
    let mut dst = DeviceBuffer::new(bytes)?;
    src.write_at(0, &page)?;
    dst.write_at(0, &page)?;
    let timer = Events::<2>::new()?;
    let mut wall: [Vec<f64>; 6] = Default::default();
    let mut event: [Vec<f64>; 6] = Default::default();
    // Both buffers remain allocated for the entire probe. hipMemcpy runs
    // on the same default stream as the events and production copy kernel.
    for rep in 0..25 {
        for lane in 0..MODES.len() {
            let i = (lane + rep) % MODES.len();
            if rep == 0 {
                // Poison the destination outside timing to detect missing or
                // partial copies even though all sources use the same data.
                receive.as_mut_slice().fill(0xa5);
                if i != 2 {
                    dst.write_at(0, receive.as_mut_slice())?;
                }
            }
            timer.mark(0)?;
            let start = Instant::now();
            if i == 4 {
                device_copy(&src, &mut dst, bytes / 2)?;
            } else if i == 5 {
                dst.write_at(0, &page)?;
            } else {
                use HipMemcpyKind::{DeviceToDevice, DeviceToHost, HostToDevice};
                let (to, from, kind): (*mut c_void, *const c_void, _) = match i {
                    0 => (dst.ptr, page.as_ptr().cast(), HostToDevice),
                    1 => (dst.ptr, pinned.ptr(), HostToDevice),
                    2 => (receive.ptr(), src.ptr, DeviceToHost),
                    3 => (dst.ptr, src.ptr, DeviceToDevice),
                    _ => unreachable!(),
                };
                // Endpoints are disjoint live allocations of `bytes` each.
                let rc = unsafe { raw_hip_memcpy(to, from, bytes, kind) };
                if rc != 0 {
                    return Err(hip_error(rc));
                }
            }
            timer.mark(1)?;
            timer.finish()?;
            let elapsed = start.elapsed().as_secs_f64() * 1e3;
            if rep >= 5 {
                let ms = timer.ms(0, 1)?;
                if ms <= 0. || elapsed <= 0. {
                    return Err(format!("unresolved transfer interval {}", MODES[i].0));
                }
                wall[i].push(elapsed);
                event[i].push(ms);
            }
            if rep == 0 || rep == 24 {
                if i != 2 {
                    dst.download(receive.as_mut_slice())?;
                }
                if receive.as_mut_slice() != page {
                    return Err(format!("{} transfer verification failed", MODES[i].0));
                }
            }
        }
    }
    let cases = (0..MODES.len())
        .map(|i| case(i, bytes, &wall[i], &event[i]))
        .collect::<Vec<_>>();
    Ok(
        json!({"schema_version":"0.2","device":ordinal,"name":d.name,"arch":d.arch,"size_bytes":bytes,
        "warmup":5,"runs":20,"cases":cases}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transfer_units_and_limits() {
        for i in 0..6 {
            assert_eq!(
                payload(i, 256 << 20),
                if i == 4 { 512 << 20 } else { 256 << 20 }
            );
        }
        let s = summary(&[1., 2., 3., 4.], 250_000_000);
        assert_eq!(s["ms"]["median"], 2.5);
        assert_eq!(s["gb_per_s"], 100.);
        for i in 0..MODES.len() {
            let result = case(i, 256 << 20, &[19.53, 19.53], &[0.104, 0.104]);
            assert_eq!(
                result["hip_interval"]["gb_per_s"].is_null(),
                i == 0 || i == 5
            );
            assert!(result["wall"]["gb_per_s"].is_number());
        }
        for size in [0, 3, 1025, usize::MAX] {
            assert!(run(0, size).is_err());
        }
        assert!(run(-1, 256).is_err());
    }
}
