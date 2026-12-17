use std::ffi::CStr;
use std::os::raw::{c_char, c_double, c_int};

extern "C" {
    fn hip_probe_device_summary() -> *const c_char;
    fn hip_probe_vecadd(n: c_int) -> c_int;
    fn hip_probe_gemm_bf16(m: c_int, n: c_int, k: c_int, iters: c_int) -> c_double;
    fn hip_probe_alloc(bytes: usize) -> c_int;

    // hipBLASLt C API, called directly from Rust.
    fn hipblasLtCreate(handle: *mut *mut std::ffi::c_void) -> c_int;
    fn hipblasLtGetVersion(handle: *mut std::ffi::c_void, version: *mut c_int) -> c_int;
    fn hipblasLtDestroy(handle: *mut std::ffi::c_void) -> c_int;
}

fn cstr(p: *const c_char) -> String {
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

fn main() {
    println!("=== rust-hip-probe ===");
    println!("build.HIP_PROBE_ROOT = {}", env!("HIP_PROBE_ROOT"));
    println!("build.HIP_PROBE_ARCH = {}", env!("HIP_PROBE_ARCH"));
    println!("\n--- device 0 ---\n{}", cstr(unsafe { hip_probe_device_summary() }));

    let bad = unsafe { hip_probe_vecadd(1 << 20) };
    println!("\nvecadd(1Mi floats): mismatches={bad} -> {}", if bad == 0 { "PASS" } else { "FAIL" });

    let a = unsafe { hip_probe_alloc(256 << 20) };
    println!("malloc+memset+free 256MiB: rc={a} -> {}", if a == 0 { "PASS" } else { "FAIL" });

    let gflops = unsafe { hip_probe_gemm_bf16(256, 256, 256, 5) };
    println!("naive bf16 GEMM 256^3: {gflops:.2} GFLOP/s");

    let mut handle: *mut std::ffi::c_void = std::ptr::null_mut();
    let st = unsafe { hipblasLtCreate(&mut handle) };
    let mut ver: c_int = 0;
    if handle.is_null() {
        println!("\nhipBLASLt: create failed st={st}");
    } else {
        unsafe { hipblasLtGetVersion(handle, &mut ver) };
        unsafe { hipblasLtDestroy(handle) };
        println!("\nhipBLASLt: create={st} version={ver} (from Rust extern \"C\", linked against libhipblaslt)");
    }
}
