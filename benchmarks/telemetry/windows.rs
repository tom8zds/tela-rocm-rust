//! Observe an existing worker without injecting anything into it. PDH accepts
//! English counter names even when Windows displays translated names.
use crate::Result;
use serde_json::{json, Value};
use std::{
    mem::size_of,
    ptr,
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use windows_sys::Win32::{
    Foundation::*,
    System::{Performance::*, ProcessStatus::*, Threading::*},
};

const SYSTEM: [(&str, &str); 7] = [
    ("available_mib", r"\Memory\Available MBytes"),
    ("committed_bytes", r"\Memory\Committed Bytes"),
    ("cache_bytes", r"\Memory\Cache Bytes"),
    ("pages_input_per_sec", r"\Memory\Pages Input/sec"),
    ("page_reads_per_sec", r"\Memory\Page Reads/sec"),
    (
        "physical_disk_read_bytes_per_sec",
        r"\PhysicalDisk(_Total)\Disk Read Bytes/sec",
    ),
    (
        "physical_disk_sec_per_read",
        r"\PhysicalDisk(_Total)\Avg. Disk sec/Read",
    ),
];
struct Counters {
    process: HANDLE,
    query: PDH_HQUERY,
}
impl Drop for Counters {
    fn drop(&mut self) {
        unsafe {
            if !self.query.is_null() {
                PdhCloseQuery(self.query);
            }
            CloseHandle(self.process);
        }
    }
}
impl Counters {
    fn open(pid: u32) -> Result<Self> {
        let process = unsafe {
            OpenProcess(
                PROCESS_QUERY_INFORMATION | PROCESS_VM_READ | PROCESS_SYNCHRONIZE,
                0,
                pid,
            )
        };
        if process.is_null() {
            return Err(std::io::Error::last_os_error().into());
        }
        let mut result = Self {
            process,
            query: ptr::null_mut(),
        };
        if unsafe { PdhOpenQueryW(ptr::null(), 0, &mut result.query) } != 0 {
            result.query = ptr::null_mut();
        }
        Ok(result)
    }
    fn counter(&self, path: &str) -> Option<PDH_HCOUNTER> {
        if self.query.is_null() {
            return None;
        }
        let wide: Vec<_> = path.encode_utf16().chain([0]).collect();
        let mut h = ptr::null_mut();
        (unsafe { PdhAddEnglishCounterW(self.query, wide.as_ptr(), 0, &mut h) } == 0).then_some(h)
    }
    fn process_stats(&self) -> (Option<usize>, Option<usize>, Option<u64>) {
        let mut m = PROCESS_MEMORY_COUNTERS_EX::default();
        m.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
        let valid =
            unsafe { K32GetProcessMemoryInfo(self.process, ptr::addr_of_mut!(m).cast(), m.cb) }
                != 0;
        let mut io = IO_COUNTERS::default();
        let read = unsafe { GetProcessIoCounters(self.process, &mut io) } != 0;
        (
            valid.then_some(m.WorkingSetSize),
            valid.then_some(m.PrivateUsage),
            read.then_some(io.ReadTransferCount),
        )
    }
}
fn formatted(h: Option<PDH_HCOUNTER>) -> Option<f64> {
    let mut val = PDH_FMT_COUNTERVALUE::default();
    let rc = unsafe { PdhGetFormattedCounterValue(h?, PDH_FMT_DOUBLE, ptr::null_mut(), &mut val) };
    if rc != 0 || val.CStatus > 1 {
        return None;
    }
    let value = unsafe { val.Anonymous.doubleValue };
    (value.is_finite() && value >= 0.).then_some(value)
}
// The PID is part of each GPU Process Memory instance. Sum its matching
// adapter instances, not another process with the same executable name.
fn gpu_bytes(h: Option<PDH_HCOUNTER>, prefix: &[u16]) -> Option<i64> {
    let h = h?;
    let (mut bytes, mut count) = (0, 0);
    let rc = unsafe {
        PdhGetFormattedCounterArrayW(h, PDH_FMT_LARGE, &mut bytes, &mut count, ptr::null_mut())
    };
    if rc != PDH_MORE_DATA || bytes == 0 || bytes > 16 << 20 {
        return None;
    }
    let mut storage = vec![0u64; (bytes as usize).div_ceil(8)];
    let base = storage.as_mut_ptr().cast::<PDH_FMT_COUNTERVALUE_ITEM_W>();
    if unsafe { PdhGetFormattedCounterArrayW(h, PDH_FMT_LARGE, &mut bytes, &mut count, base) } != 0
        || count as usize * size_of::<PDH_FMT_COUNTERVALUE_ITEM_W>() > storage.len() * 8
    {
        return None;
    }
    let mut total = None;
    for item in unsafe { std::slice::from_raw_parts(base, count as usize) } {
        let name = item.szName as usize;
        if name < base as usize
            || name % 2 != 0
            || name.checked_add(prefix.len() * 2)? > base as usize + storage.len() * 8
        {
            continue;
        }
        if unsafe { std::slice::from_raw_parts(item.szName, prefix.len()) } != prefix {
            continue;
        }
        if item.FmtValue.CStatus > 1 {
            return None;
        }
        let n = unsafe { item.FmtValue.Anonymous.largeValue };
        if n < 0 {
            return None;
        }
        total = Some(total.unwrap_or(0i64).checked_add(n)?);
    }
    total
}
pub fn watch(pid: u32, duration: u64) -> Result<()> {
    if pid == 0 || !(1..=86400).contains(&duration) {
        return Err("expected an engine PID and 1..86400 seconds".into());
    }
    let counters = Counters::open(pid)?;
    let fields = SYSTEM.map(|(k, path)| (k, counters.counter(path)));
    let dedicated = counters.counter(r"\GPU Process Memory(*)\Dedicated Usage");
    let shared = counters.counter(r"\GPU Process Memory(*)\Shared Usage");
    let prefix: Vec<u16> = format!("pid_{pid}_").encode_utf16().collect();
    let start = Instant::now();
    let mut prev: Option<(std::time::Duration, Option<u64>)> = None;
    let mut previous_ok = false;
    loop {
        let collected =
            !counters.query.is_null() && unsafe { PdhCollectQueryData(counters.query) } == 0;
        let now = start.elapsed();
        let (rss, private, read) = counters.process_stats();
        let dt = prev.map(|(t, _)| (now - t).as_secs_f64());
        let throughput = prev.and_then(|(_, last): (_, Option<u64>)| {
            Some(read?.checked_sub(last?)? as f64 / dt.filter(|v| *v > 0.)?)
        });
        let mut sample = json!({"schema_version":"0.2","pid":pid,"elapsed_ms":now.as_secs_f64()*1000.,
            "unix_ms":SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis(),"interval_s":dt,
            "working_set_bytes":rss,"private_bytes":private,"io_read_bytes":read,"io_read_bytes_per_sec":throughput,
            "gpu_dedicated_bytes":collected.then(||gpu_bytes(dedicated,&prefix)).flatten(),
            "gpu_shared_bytes":collected.then(||gpu_bytes(shared,&prefix)).flatten()});
        for (index, (name, counter)) in fields.iter().enumerate() {
            let v = if collected && (index < 3 || previous_ok) {
                formatted(*counter)
            } else {
                None
            };
            sample[*name] = Value::from(v);
        }
        for (key, rate) in [
            (
                "physical_disk_read_bytes",
                "physical_disk_read_bytes_per_sec",
            ),
            ("page_reads", "page_reads_per_sec"),
        ] {
            sample[key] = json!(dt.and_then(|sec| Some(sec * sample[rate].as_f64()?)));
        }
        println!("{sample}");
        prev = Some((now, read));
        previous_ok = collected;
        if now.as_secs() >= duration {
            break;
        }
        match unsafe { WaitForSingleObject(counters.process, 250) } {
            WAIT_OBJECT_0 => break,
            WAIT_TIMEOUT => (),
            _ => return Err(std::io::Error::last_os_error().into()),
        }
    }
    Ok(())
}
