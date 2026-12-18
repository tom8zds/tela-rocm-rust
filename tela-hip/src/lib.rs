//! GPU (HIP) primitives for the tela port, plus the thin Rust wrappers around them.
//!
//! Only the int8 ConvRot GEMM exists so far. Every function here is `extern "C"` with
//! plain-old-data arguments, so no bindgen is needed.

#[cfg(test)]
mod attention_probe;
mod events;
pub mod measure;
pub mod transfer_probe;
mod memory;
pub use memory::{release_staging, DeviceBuffer, PinnedBuffer};

pub mod attn_bf16;
pub mod attn_int8;
pub mod edit_gpu;
pub mod video_generation;
pub mod video_execution;
pub mod video_int4;
pub mod video_lora;
mod video_kitchen;
mod video_timing;
pub mod video_block;
mod video_preload;
pub mod video_forward;
pub mod latent_upscaler;
pub mod video_inpaint;
pub mod video_decode;
pub mod video_encode;
pub mod audio_decode;
pub mod audio_encode;
pub mod dev_block;
pub mod vae_gpu;
pub mod bf16_gpu;
pub mod tier_cache;
pub mod video_upscale;

use std::ffi::c_void;
use std::os::raw::c_int;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

#[repr(C)]
#[derive(Clone, Copy)]
pub enum HipMemcpyKind {
    HostToHost = 0,
    HostToDevice = 1,
    DeviceToHost = 2,
    DeviceToDevice = 3,
}

extern "C" {
    fn hipSetDevice(device: c_int) -> c_int;
    fn hipGetDeviceCount(count: *mut c_int) -> c_int;
    fn tela_hip_device_info(device: c_int, arch: *mut std::ffi::c_char, capacity: usize, total: *mut usize, luid: *mut u8) -> c_int;
    fn hipDeviceGetName(name: *mut std::ffi::c_char, len:c_int, device:c_int) -> c_int;
    fn hip_device_sync() -> c_int;
    fn hip_attn_flash(q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void,
                      rows: c_int, heads: c_int, head_dim: c_int, scale: f32) -> c_int;
    fn hip_convrot_gemm_i8(q: *const c_void, codes: *const c_void, acc: *mut c_void, m: c_int,
                           n: c_int, k: c_int) -> c_int;
    #[cfg(tela_gfx1030)]
    fn hip_convrot_gemm_i8_dot4(
        q: *const c_void,
        codes: *const c_void,
        acc: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
    ) -> c_int;
    fn hip_convrot_gemm_i8_wmma(q: *const c_void, codes: *const c_void, acc: *mut c_void,
                                m: c_int, n: c_int, k: c_int) -> c_int;
    fn hip_convrot_gemm_i8_pipeline(q: *const c_void, codes: *const c_void, acc: *mut c_void,
                                    m: c_int, n: c_int, k: c_int) -> c_int;
    fn hip_convrot_gemm_i8_lds(q: *const c_void, codes: *const c_void, acc: *mut c_void,
                               m: c_int, n: c_int, k: c_int) -> c_int;
    fn hip_convrot_gemm_i8_reg(q: *const c_void, codes: *const c_void, acc: *mut c_void,
                               m: c_int, n: c_int, k: c_int) -> c_int;
    fn hip_gemm_i8_small_m(q: *const c_void, w: *const c_void, acc: *mut c_void, m: c_int,
                           n: c_int, k: c_int) -> c_int;
    fn hipMalloc(ptr: *mut *mut c_void, size: usize) -> c_int;
    fn hipFree(ptr: *mut c_void) -> c_int;
    #[link_name = "hipMemcpy"]
    fn raw_hip_memcpy(dst: *mut c_void, src: *const c_void, size: usize, kind: HipMemcpyKind) -> c_int;
    fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> c_int;
    fn hipHostMalloc(ptr: *mut *mut c_void, size: usize, flags: u32) -> c_int;
    fn hip_w4a8_to_i8(packed: *const c_void, codebook: *const c_void, s_channel: *const c_void,
                      s_rel: *const c_void, out: *mut c_void, out_scale: *mut c_void, n: c_int,
                      k: c_int, group: c_int, num_groups: c_int) -> c_int;
    fn hip_quantize_rows_plain(
        x: *const f32,
        q: *mut c_void,
        sx: *mut c_void,
        m: c_int,
        k: c_int,
    ) -> c_int;
    fn hip_quantize_rows_plain_bf16(x: *const c_void, q: *mut c_void, sx: *mut c_void,
                                    m: c_int, k: c_int) -> c_int;
    fn hipHostFree(ptr: *mut c_void) -> c_int;
    fn hipGetErrorString(code: c_int) -> *const std::os::raw::c_char;
}

#[allow(non_snake_case)]
unsafe fn hipMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: HipMemcpyKind) -> c_int {
    let rc = raw_hip_memcpy(dst, src, bytes, kind);
    if rc == 0 { measure::transfer(kind, bytes); }
    rc
}

/// HIP device ordinals are per-thread. Call on the thread owning the render session.
pub fn select_device(device:i32)->Result<(),String>{
    #[cfg(tela_gfx1030)]
    if !visible_devices()?
        .iter()
        .any(|gpu| gpu.ordinal == device && gpu.arch == "gfx1030")
    {
        return Err("selected HIP device must be gfx1030 for this build".into());
    }
    let rc=unsafe {hipSetDevice(device)};
    if rc==0 {Ok(())}else{Err(hip_error(rc))}
}
pub fn device_name(device:i32)->Result<String,String>{
    let mut bytes=[0u8;256];
    let rc=unsafe {hipDeviceGetName(bytes.as_mut_ptr().cast(),255,device)};
    if rc!=0{return Err(hip_error(rc));}
    Ok(String::from_utf8_lossy(bytes.split(|&b|b==0).next().unwrap_or_default()).into_owned())
}

pub struct DeviceInfo {
    pub ordinal: i32,
    pub name: String,
    pub arch: String,
    pub total_bytes: usize,
    /// Windows adapter LUID; do not infer it from the device ordinal.
    pub adapter_luid: Option<u64>,
}

/// Preserve the visible HIP ordinals. Only the selected adapter has a live
/// memory budget, so do not call hipSetDevice on the others during discovery.
pub fn visible_devices() -> Result<Vec<DeviceInfo>, String> {
    let mut count = 0;
    let rc = unsafe { hipGetDeviceCount(&mut count) };
    if rc != 0 {
        return Err(hip_error(rc));
    }
    (0..count).map(|ordinal| {
        let mut arch = [0u8; 256];
        let mut total_bytes = 0;
        let mut luid = [0u8; 8];
        let rc = unsafe {
            tela_hip_device_info(ordinal, arch.as_mut_ptr().cast(), arch.len(), &mut total_bytes, luid.as_mut_ptr())
        };
        if rc != 0 {
            return Err(hip_error(rc));
        }
        let arch = arch.split(|&b| b == 0 || b == b':').next().unwrap_or_default();
        Ok(DeviceInfo {
            ordinal,
            name: device_name(ordinal)?,
            arch: String::from_utf8_lossy(arch).into_owned(),
            total_bytes,
            adapter_luid: std::num::NonZeroU64::new(u64::from_le_bytes(luid)).map(|id| id.get()),
        })
    }).collect()
}

pub(crate) fn hip_error(code: c_int) -> String {
    if code == 0 {
        return "success".to_string();
    }
    let s = unsafe { std::ffi::CStr::from_ptr(hipGetErrorString(code)) };
    format!("HIP error {code}: {}", s.to_string_lossy())
}

/// Default headroom kept free on the device.
///
/// Windows is not a compute-only machine: WDDM will happily let an allocation that does not
/// fit spill into system memory (at PCIe speed) instead of failing, and the desktop itself
/// holds VRAM. Keeping a margin makes over-allocation a clean error instead of a silent
/// 10x slowdown. `tela-amd` hit exactly this on the RX 9070.
pub const DEFAULT_RESERVE_BYTES: u64 = 512 * 1024 * 1024;

/// Device memory accounting shared by every [`DeviceBuffer`].
///
/// Tracks what *this process* has allocated through this crate, so the budget can be
/// checked before an allocation instead of after a failure.
#[derive(Clone, Default)]
pub struct VramTracker {
    used: Arc<AtomicU64>,
}

impl VramTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn used_bytes(&self) -> u64 {
        self.used.load(Ordering::Relaxed)
    }

    fn add(&self, bytes: u64) {
        self.used.fetch_add(bytes, Ordering::Relaxed);
    }

    fn sub(&self, bytes: u64) {
        self.used.fetch_sub(bytes, Ordering::Relaxed);
    }
}

/// Block until the device queue is empty and propagate asynchronous kernel failures.
pub fn try_device_wait() -> Result<(), String> {
    let rc = unsafe { hip_device_sync() };
    if rc != 0 {
        return Err(hip_error(rc));
    }
    Ok(())
}

/// Block until the device queue is empty (diagnostics only).
pub fn device_wait() {
    let _ = try_device_wait();
}

/// A device memory budget: total VRAM, a reserve that must stay free, and live usage.
#[derive(Clone)]
pub struct VramBudget {
    pub total: u64,
    pub reserve: u64,
    pub tracker: VramTracker,
}

impl VramBudget {
    /// Query the device and build a budget that keeps `reserve` bytes free.
    ///
    /// `reserve` of `None` uses [`DEFAULT_RESERVE_BYTES`] (512 MiB), overridable with
    /// `TELA_VRAM_RESERVE_MB`.
    pub fn query(reserve: impl Into<Option<u64>>) -> Result<Self, String> {
        let reserve = reserve.into().unwrap_or_else(|| {
            std::env::var("TELA_VRAM_RESERVE_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map(|mb| mb * 1024 * 1024)
                .unwrap_or(DEFAULT_RESERVE_BYTES)
        });
        let (mut free, mut total) = (0usize, 0usize);
        let rc = unsafe { hipMemGetInfo(&mut free, &mut total) };
        if rc != 0 {
            return Err(hip_error(rc));
        }
        Ok(Self {
            total: total as u64,
            reserve,
            tracker: VramTracker::new(),
        })
    }

    /// Bytes this process may still allocate before touching the reserve.
    ///
    /// Queries the driver every time: `total` is the card's capacity, not what is actually
    /// free (the desktop holds some), and other processes can take memory at any moment.
    pub fn available(&self) -> u64 {
        let (free, _total) = vram_info();
        free.saturating_sub(self.reserve)
    }

    /// Live `(free, total)` in bytes, straight from the driver.
    pub fn live(&self) -> (u64, u64) {
        vram_info()
    }

    /// True when `bytes` still fits inside the budget.
    pub fn can_fit(&self, bytes: u64) -> bool {
        bytes <= self.available()
    }

    /// How many blocks of `block_bytes` fit, leaving the reserve untouched.
    pub fn blocks_that_fit(&self, block_bytes: u64) -> usize {
        Self::blocks_within(self.available(), block_bytes)
    }

    /// Pure arithmetic behind [`Self::blocks_that_fit`]: how many `block_bytes` fit in `budget`.
    pub fn blocks_within(budget: u64, block_bytes: u64) -> usize {
        if block_bytes == 0 {
            return 0;
        }
        (budget / block_bytes) as usize
    }
}

/// Which kernel backs a GEMM call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmKernel {
    /// Plain tiled kernel, one int32 MAC per thread iteration. The correctness baseline.
    Naive,
    /// Signed packed INT8 dot products, predicated 64x64x32 tiles.
    #[cfg(tela_gfx1030)]
    Dot4,
    /// One 16x16 rocWMMA fragment per wave. M, N, K must be multiples of 16.
    Wmma,
    /// Reuse operands across eight fragments per wave. Requires complete 64x128x16 tiles.
    Register,
    /// 64x32x64 LDS staging, predicated input and output edges. K must be a multiple of 16.
    Lds,
    /// Double-buffered 64x64x32 LDS pipeline. K must be a multiple of 16.
    Pipeline,
}

type GemmFn = unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, c_int, c_int, c_int) -> c_int;

impl GemmKernel {
    /// Validate an explicit diagnostic before allocating buffers or launching HIP.
    pub fn check_supported(self) -> Result<(), String> {
        #[cfg(tela_gfx1030)]
        if !matches!(self, Self::Naive | Self::Dot4) {
            return Err(format!(
                "{self:?} requires WMMA, unsupported on gfx1030. Use Dot4 or Naive."
            ));
        }
        Ok(())
    }

    // Apply only to model defaults. Explicit kernel diagnostics must keep
    // their original entry points and report unsupported WMMA on RDNA2.
    fn native(self) -> Self {
        #[cfg(tela_gfx1030)]
        {
            if self == Self::Naive {
                self
            } else {
                Self::Dot4
            }
        }
        #[cfg(not(tela_gfx1030))]
        {
            self
        }
    }

    // DOT4 masks both edge tiles. Preserve the original image workspace and
    // launch dimensions for RDNA 3, including the register kernel.
    fn projection_rows(self, m: usize) -> usize {
        #[cfg(tela_gfx1030)]
        if self == Self::Dot4 {
            return m;
        }
        m.next_multiple_of(64)
    }

    fn launcher(self) -> GemmFn {
        match self {
            Self::Naive => hip_convrot_gemm_i8,
            #[cfg(tela_gfx1030)]
            Self::Dot4 => hip_convrot_gemm_i8_dot4,
            Self::Wmma => hip_convrot_gemm_i8_wmma,
            Self::Register => hip_convrot_gemm_i8_reg,
            Self::Lds => hip_convrot_gemm_i8_lds,
            Self::Pipeline => hip_convrot_gemm_i8_pipeline,
        }
    }
}

/// Run `acc = q 路 codes岬€` with the requested kernel and return the `[m, n]` int32 result.
///
/// Keep the shapes small: these are the M0 primitives, not the production GEMM. Large
/// hipBLASLt shapes have wedged this machine's display driver; see the env doc 搂3.
pub fn convrot_gemm_i8_with(
    q: &[i8],
    codes: &[i8],
    m: usize,
    n: usize,
    k: usize,
    kernel: GemmKernel,
) -> Result<Vec<i32>, String> {
    kernel.check_supported()?;
    if q.len() != m * k {
        return Err(format!("q must be [{m}, {k}], got {} elements", q.len()));
    }
    if codes.len() != n * k {
        return Err(format!("codes must be [{n}, {k}], got {} elements", codes.len()));
    }
    let d_q = DeviceBuffer::upload(q)?;
    let d_codes = DeviceBuffer::upload(codes)?;
    let d_acc = DeviceBuffer::new(m * n * std::mem::size_of::<i32>())?;

    let rc = unsafe {
        kernel.launcher()(d_q.ptr, d_codes.ptr, d_acc.ptr, m as c_int, n as c_int, k as c_int)
    };
    if rc != 0 {
        return Err(hip_error(rc));
    }

    let mut acc = vec![0i32; m * n];
    d_acc.download(&mut acc)?;
    Ok(acc)
}

/// `acc[i][j] = sum_k q[i][k] * codes[j][k]` on the GPU, int32 accumulate (plain kernel).
///
/// `q` is `[m, k]`, `codes` is `[n, k]`; the result is `[m, n]`.
///
/// Keep the shapes small: this is the M0 parity primitive, not the production GEMM.
pub fn convrot_gemm_i8(
    q: &[i8],
    codes: &[i8],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<i32>, String> {
    convrot_gemm_i8_with(q, codes, m, n, k, GemmKernel::Naive)
}

/// Time `iters` launches of a GEMM kernel; returns (gflops, milliseconds_per_iter).
///
/// Upload happens once, so the number is kernel time plus one device sync per call.
pub fn bench_convrot_gemm_i8(
    q: &[i8],
    codes: &[i8],
    m: usize,
    n: usize,
    k: usize,
    kernel: GemmKernel,
    iters: usize,
) -> Result<(f64, f64), String> {
    kernel.check_supported()?;
    if q.len() != m * k || codes.len() != n * k {
        return Err("shape mismatch".to_string());
    }
    let d_q = DeviceBuffer::upload(q)?;
    let d_codes = DeviceBuffer::upload(codes)?;
    let d_acc = DeviceBuffer::new(m * n * std::mem::size_of::<i32>())?;

    // Warm-up launch (JIT / module load).
    let ffi = |kernel: GemmKernel| unsafe {
        kernel.launcher()(d_q.ptr, d_codes.ptr, d_acc.ptr, m as c_int, n as c_int, k as c_int)
    };
    let rc = ffi(kernel);
    if rc != 0 {
        return Err(hip_error(rc));
    }

    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        let rc = ffi(kernel);
        if rc != 0 {
            return Err(hip_error(rc));
        }
    }
    let elapsed = t0.elapsed();
    let per_ms = elapsed.as_secs_f64() * 1000.0 / iters as f64;
    let flops = 2.0 * m as f64 * n as f64 * k as f64;
    Ok((flops / (per_ms / 1000.0) / 1e9, per_ms))
}

#[cfg(test)]
mod budget_tests {
    use super::*;

    /// Pure arithmetic: no GPU needed, so this runs anywhere.
    fn fake(total: u64, reserve: u64) -> VramBudget {
        VramBudget { total, reserve, tracker: VramTracker::new() }
    }

    #[test]
    fn reserve_is_never_offered_to_callers() {
        // `available()` is deliberately live (it asks the driver), so the arithmetic is
        // pinned on the pure helper instead.
        let total = 16 * 1024 * 1024 * 1024u64;
        let reserve = 512 * 1024 * 1024u64;
        assert_eq!(VramBudget::blocks_within(total - reserve, 15 * 1024 * 1024 * 1024), 1);
        assert_eq!(
            VramBudget::blocks_within(total - reserve, total - reserve + 1),
            0,
            "one byte past the reserve must not fit"
        );
        assert_eq!(VramBudget::blocks_within(total - reserve, total - reserve), 1);
        let _ = fake(total, reserve);
    }

    #[test]
    fn blocks_that_fit_respects_the_reserve() {
        let total = 16 * 1024 * 1024 * 1024u64;
        let reserve = 512 * 1024 * 1024u64;
        let block = 385 * 1024 * 1024u64;
        let n = VramBudget::blocks_within(total - reserve, block);
        assert_eq!(n, 41);
        // n blocks fit inside the budget, n+1 overflow it.
        assert!(n as u64 * block <= total - reserve);
        assert!((n as u64 + 1) * block > total - reserve);
    }

    #[test]
    fn tracker_accounts_allocation_lifetime() {
        let t = VramTracker::new();
        assert_eq!(t.used_bytes(), 0);
        t.add(1000);
        assert_eq!(t.used_bytes(), 1000);
        t.sub(400);
        assert_eq!(t.used_bytes(), 600);
    }
}

/// Weights resident on the device for the WMMA int8 GEMM.
pub struct GpuConvRotWeights {
    codes: DeviceBuffer,
    scale_dev: DeviceBuffer,
    pub n: usize,
    pub k: usize,
    pub scale: Vec<f32>,
    /// Plain weights skip the Hadamard rotation. H3 W4A8 retains the ConvRot basis.
    pub plain: bool,
    scratch: std::sync::Arc<DeviceScratch>,
}

impl GpuConvRotWeights {
    pub fn upload(codes: &[i8], scale: Vec<f32>, n: usize, k: usize) -> Result<Self, String> {
        Self::upload_shared(codes, scale, n, k, DeviceScratch::new())
    }

    pub fn upload_shared(
        codes: &[i8],
        scale: Vec<f32>,
        n: usize,
        k: usize,
        scratch: std::sync::Arc<DeviceScratch>,
    ) -> Result<Self, String> {
        if codes.len() != n * k {
            return Err(format!("codes must be [{n}, {k}], got {}", codes.len()));
        }
        Ok(Self {
            codes: DeviceBuffer::upload(codes)?,
            scale_dev: DeviceBuffer::upload(&scale)?,
            n,
            k,
            scale,
            plain: false,
            scratch,
        })
    }

    /// Dequantize an asymmetric W4A8 weight and re-quantize it to plain per-row int8.
    ///
    /// `packed` is `[n, k/2]` int8 (low nibble = even k, high = odd), `codebook` 16 f32,
    /// `s_channel` `[n]` f32, `s_rel` `[n, k/group]` float8_e4m3fn. Mirrors ComfyUI's own
    /// bridge: dequantize to f32, then `quantize_int8_axiswise` per output row.
    #[allow(clippy::too_many_arguments)]
    pub fn from_w4a8(
        packed: &[i8],
        codebook: &[f32],
        s_channel: &[f32],
        s_rel: &[u8],
        n: usize,
        k: usize,
        group: usize,
        scratch: std::sync::Arc<DeviceScratch>,
    ) -> Result<Self, String> {
        let num_groups = k / group;
        if packed.len() != n * (k / 2) {
            return Err(format!("packed must be [{n}, {}], got {}", k / 2, packed.len()));
        }
        if codebook.len() != 16 || s_channel.len() != n || s_rel.len() != n * num_groups {
            return Err("W4A8 scale tensors have the wrong length".into());
        }
        let d_packed = DeviceBuffer::upload(packed)?;
        let d_cb = DeviceBuffer::upload(codebook)?;
        let d_sc = DeviceBuffer::upload(s_channel)?;
        let d_rel = DeviceBuffer::upload(s_rel)?;
        let codes = DeviceBuffer::new(n * k)?;
        let scale_dev = DeviceBuffer::new(n * 4)?;
        let rc = unsafe {
            hip_w4a8_to_i8(
                d_packed.ptr,
                d_cb.ptr,
                d_sc.ptr,
                d_rel.ptr,
                codes.ptr,
                scale_dev.ptr,
                n as c_int,
                k as c_int,
                group as c_int,
                num_groups as c_int,
            )
        };
        if rc != 0 {
            return Err(hip_error(rc));
        }
        let mut scale = vec![0f32; n];
        scale_dev.download(&mut scale)?;
        // The W4A8 checkpoint holds weights *in the ConvRot basis* (verified: un-rotated int8
        // codes correlate 0.997 with these), so the ordinary rotated-activation prep applies.
        Ok(Self { codes, scale_dev, n, k, scale, plain: false, scratch })
    }

    /// Allocate `[n, k]` codes and `[n]` scales without loading them; [`PackedW4a8::materialize`]
    /// fills them.
    pub fn empty(n: usize, k: usize, scratch: std::sync::Arc<DeviceScratch>) -> Result<Self, String> {
        Ok(Self {
            codes: DeviceBuffer::new(n * k)?,
            scale_dev: DeviceBuffer::new(n * 4)?,
            n,
            k,
            scale: Vec::new(),
            plain: false,
            scratch,
        })
    }

    /// Device buffer holding the `[n, k]` codes (tests download it).
    pub fn codes_buf(&self) -> &DeviceBuffer {
        &self.codes
    }

    /// Raw device pointer to the `[n, k]` codes.
    pub fn codes_ptr(&self) -> *mut c_void {
        self.codes.ptr
    }

    /// Device buffer holding the `[n]` row scales.
    pub fn scale_buf(&self) -> &DeviceBuffer {
        &self.scale_dev
    }

    /// Bytes this layer occupies on the device.
    pub fn device_bytes(&self) -> usize {
        self.n * self.k
    }
}

/// A W4A8 projection kept in its **packed** form on the device: 4-bit codes plus the
/// per-group scales, i.e. half the bytes of the int8 codes it expands to.
///
/// This is what stays resident in VRAM; [`Self::materialize`] expands it into a
/// [`GpuConvRotWeights`] right before the block runs. Expanding costs a few milliseconds of
/// VRAM bandwidth, which is far cheaper than streaming the int8 form from host memory.
pub struct PackedW4a8 {
    codes: DeviceBuffer,
    s_rel: DeviceBuffer,
    s_channel: DeviceBuffer,
    n: usize,
    k: usize,
    group: usize,
    bytes: usize,
}

impl PackedW4a8 {
    pub fn load(
        packed: &[u8],
        s_channel: &[f32],
        s_rel: &[u8],
        n: usize,
        k: usize,
        group: usize,
    ) -> Result<Self, String> {
        Self::load_with(packed, s_channel, s_rel, n, k, group, |data| {
            DeviceBuffer::upload(data)
        })
    }

    /// The source reader already owns a page-locked slot for both tensors.
    pub fn load_direct(
        packed: &[u8],
        s_channel: &[f32],
        s_rel: &[u8],
        n: usize,
        k: usize,
        group: usize,
    ) -> Result<Self, String> {
        Self::load_with(
            packed,
            s_channel,
            s_rel,
            n,
            k,
            group,
            DeviceBuffer::upload_direct,
        )
    }

    fn load_with(
        packed: &[u8],
        s_channel: &[f32],
        s_rel: &[u8],
        n: usize,
        k: usize,
        group: usize,
        upload: impl Fn(&[u8]) -> Result<DeviceBuffer, String>,
    ) -> Result<Self, String> {
        if group == 0 || k % group != 0 || k % 2 != 0 || n.checked_mul(k).is_none() {
            return Err("invalid W4A8 shape".into());
        }
        let num_groups = k / group;
        if packed.len() != n * (k / 2) {
            return Err(format!(
                "packed must be [{n}, {}], got {}",
                k / 2,
                packed.len()
            ));
        }
        if s_channel.len() != n || s_rel.len() != n * num_groups {
            return Err("W4A8 scale tensors have the wrong length".into());
        }
        Ok(Self {
            codes: upload(packed)?,
            s_rel: upload(s_rel)?,
            s_channel: DeviceBuffer::upload(s_channel)?,
            n,
            k,
            group,
            bytes: packed.len() + s_rel.len() + s_channel.len() * 4,
        })
    }

    /// Bytes this projection occupies on the device while packed.
    pub fn device_bytes(&self) -> usize {
        self.bytes
    }

    pub fn materialize(
        &self,
        codebook: &DeviceBuffer,
        out: &mut GpuConvRotWeights,
    ) -> Result<(), String> {
        if out.n != self.n || out.k != self.k {
            return Err("packed/materialize shape mismatch".into());
        }
        let num_groups = self.k / self.group;
        let rc = unsafe {
            hip_w4a8_to_i8(
                self.codes.ptr,
                codebook.ptr,
                self.s_channel.ptr,
                self.s_rel.ptr,
                out.codes.ptr,
                out.scale_dev.ptr,
                self.n as c_int,
                self.k as c_int,
                self.group as c_int,
                num_groups as c_int,
            )
        };
        if rc != 0 {
            return Err(hip_error(rc));
        }
        Ok(())
    }
}

// The small-M kernel loads complete dwords. A tail shorter than four
// bytes must go to a predicated kernel, even for a single prompt token.
fn text_gemm(m: usize, k: usize, default: GemmKernel) -> (GemmFn, usize) {
    if m <= 8 && k.is_multiple_of(4) {
        return (hip_gemm_i8_small_m, m);
    }
    let kernel = default.native();
    if !cfg!(tela_gfx1030) && !k.is_multiple_of(16) {
        return (GemmKernel::Naive.launcher(), m);
    }
    let rows = if kernel == GemmKernel::Wmma {
        kernel.projection_rows(m)
    } else {
        m
    };
    (kernel.launcher(), rows)
}

/// `acc = q · codesᵀ` with resident weights. Only WMMA needs padded host rows.
pub fn gemm_i8(weights: &GpuConvRotWeights, q: &[i8], m: usize) -> Result<Vec<i32>, String> {
    if q.len() != m * weights.k {
        return Err(format!("q must be [{m}, {}], got {}", weights.k, q.len()));
    }
    let (launch, rows) = text_gemm(m, weights.k, GemmKernel::Wmma);
    let d_q = if rows == m {
        DeviceBuffer::upload(q)?
    } else {
        let mut padded = vec![0i8; rows * weights.k];
        padded[..q.len()].copy_from_slice(q);
        DeviceBuffer::upload(&padded)?
    };
    let d_acc = DeviceBuffer::new(rows * weights.n * std::mem::size_of::<i32>())?;
    let rc = unsafe {
        launch(
            d_q.ptr,
            weights.codes.ptr,
            d_acc.ptr,
            rows as c_int,
            weights.n as c_int,
            weights.k as c_int,
        )
    };
    if rc != 0 {
        return Err(hip_error(rc));
    }
    let mut acc = vec![0i32; m * weights.n];
    d_acc.download(&mut acc)?;
    Ok(acc)
}

/// Build a `ConvRotInt8Linear` whose GEMMs run on the tensor cores, keeping only the row
/// scales on the host.
pub fn device_linear(
    codes: &[i8],
    scale: Vec<f32>,
    n: usize,
    k: usize,
) -> Result<tela_core::convrot::ConvRotInt8Linear, String> {
    device_linear_shared(codes, scale, n, k, DeviceScratch::new())
}

/// Same, but sharing one scratch pool across every linear of the model.
pub fn device_linear_shared(
    codes: &[i8],
    scale: Vec<f32>,
    n: usize,
    k: usize,
    scratch: std::sync::Arc<DeviceScratch>,
) -> Result<tela_core::convrot::ConvRotInt8Linear, String> {
    let weights = GpuConvRotWeights::upload_shared(codes, scale.clone(), n, k, scratch)?;
    Ok(tela_core::convrot::ConvRotInt8Linear::new_device_only(
        scale,
        None,
        n,
        k,
        std::sync::Arc::new(weights),
    ))
}


extern "C" {
    fn hip_convrot_prepare(
        x: *const std::os::raw::c_float,
        h: *const f64,
        xr: *mut f64,
        m: c_int,
        k: c_int,
        q: *mut c_void,
        sx: *mut std::os::raw::c_float,
    ) -> c_int;
}

/// Reusable device scratch shared by every GPU linear, so the hot path allocates nothing.
pub struct DeviceScratch {
    text_pipeline: bool,
    state: std::sync::Mutex<ScratchState>,
}


#[derive(Default)]
struct ScratchState {
    h: Option<DeviceBuffer>,
    x: Option<DeviceBuffer>,
    xr: Option<DeviceBuffer>,
    q: Option<DeviceBuffer>,
    sx: Option<DeviceBuffer>,
    cap_x: usize,
    cap_xr: usize,
    cap_q: usize,
    cap_sx: usize,
    acc: Option<DeviceBuffer>,
    cap_acc: usize,
}

impl DeviceScratch {
    pub fn new() -> std::sync::Arc<Self> {
        Self::for_text(false)
    }

    /// Opt into the device H4 transform and bounded int8 GEMM for text.
    pub fn for_text(text_pipeline: bool) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self { text_pipeline, state: std::sync::Mutex::new(ScratchState::default()) })
    }
}

impl ScratchState {
    /// Ensure slot `idx` holds at least `need` bytes, growing it if necessary.
    fn ensure(&mut self, idx: usize, need: usize) -> Result<(), String> {
        let (slot, cap) = match idx {
            0 => (&mut self.x, &mut self.cap_x),
            1 => (&mut self.xr, &mut self.cap_xr),
            2 => (&mut self.q, &mut self.cap_q),
            3 => (&mut self.sx, &mut self.cap_sx),
            _ => (&mut self.acc, &mut self.cap_acc),
        };
        if slot.is_none() || *cap < need {
            *slot = Some(DeviceBuffer::new(need)?);
            *cap = need;
        }
        Ok(())
    }

    fn ptr(&self, idx: usize) -> *mut c_void {
        let slot = match idx {
            0 => &self.x,
            1 => &self.xr,
            2 => &self.q,
            3 => &self.sx,
            _ => &self.acc,
        };
        slot.as_ref().expect("slot initialised").ptr
    }
}

impl GpuConvRotWeights {
    /// Fused rotation + quantization + GEMM, all on the device, reusing shared scratch.
    pub fn fused_forward(&self, x: &[f32], m: usize) -> Result<(Vec<i32>, Vec<f32>), String> {
        if x.len() != m * self.k {
            return Err(format!("x must be [{m}, {}], got {}", self.k, x.len()));
        }
        let mut st = self.scratch.state.lock().unwrap();

        // The Hadamard table never changes: upload it once.
        if !self.plain && !self.scratch.text_pipeline && st.h.is_none() {
            st.h = Some(DeviceBuffer::upload(tela_core::convrot::hadamard256_cached())?);
        }
        let x_bytes = m * self.k * std::mem::size_of::<f32>();
        let xr_bytes = m * self.k * std::mem::size_of::<f64>();
        let q_bytes = m * self.k;
        let sx_bytes = m * std::mem::size_of::<f32>();

        for (idx, bytes) in [(0usize, x_bytes), (1, xr_bytes), (2, q_bytes), (3, sx_bytes)] {
            st.ensure(idx, bytes)?;
        }
        unsafe {
            let rc = hipMemcpy(
                st.ptr(0),
                x.as_ptr() as *const c_void,
                x_bytes,
                HipMemcpyKind::HostToDevice,
            );
            if rc != 0 {
                return Err(hip_error(rc));
            }
        }
        let rc = unsafe {
            if self.plain {
                // The host uploaded FP32. The BF16 quantizer is only for
                // device-resident DiT inputs.
                hip_quantize_rows_plain(
                    st.ptr(0).cast(),
                    st.ptr(2),
                    st.ptr(3),
                    m as c_int,
                    self.k as c_int,
                )
            } else {
                let h =
                    st.h.as_ref()
                        .map_or(std::ptr::null(), |h| h.ptr as *const f64);
                hip_convrot_prepare(
                    st.ptr(0).cast(),
                    h,
                    st.ptr(1).cast(),
                    m as c_int,
                    self.k as c_int,
                    st.ptr(2),
                    st.ptr(3).cast(),
                )
            }
        };
        if rc != 0 {
            return Err(hip_error(rc));
        }
        let (d_q_ptr2, d_sx_ptr2) = (st.ptr(2), st.ptr(3));

        if m <= 8 || self.plain || self.scratch.text_pipeline || cfg!(tela_gfx1030) {
            // Both the pipeline and DOT4 accept the exact number of rows.
            st.ensure(4, m * self.n * std::mem::size_of::<i32>())?;
            let d_acc = st.ptr(4);
            let (launch, _) = text_gemm(m, self.k, GemmKernel::Pipeline);
            let rc = unsafe {
                launch(
                    d_q_ptr2,
                    self.codes.ptr,
                    d_acc,
                    m as c_int,
                    self.n as c_int,
                    self.k as c_int,
                )
            };
            if rc != 0 {
                return Err(hip_error(rc));
            }
            let mut acc = vec![0i32; m * self.n];
            let mut sx = vec![0f32; m];
            unsafe {
                let rc = hipMemcpy(
                    acc.as_mut_ptr() as *mut c_void,
                    d_acc,
                    acc.len() * 4,
                    HipMemcpyKind::DeviceToHost,
                );
                if rc != 0 {
                    return Err(hip_error(rc));
                }
                let rc = hipMemcpy(
                    sx.as_mut_ptr() as *mut c_void,
                    d_sx_ptr2,
                    sx_bytes,
                    HipMemcpyKind::DeviceToHost,
                );
                if rc != 0 {
                    return Err(hip_error(rc));
                }
            }
            drop(st);
            return Ok((acc, sx));
        }

        let mut q = vec![0i8; m * self.k];
        let mut sx = vec![0f32; m];
        unsafe {
            let rc = hipMemcpy(
                q.as_mut_ptr() as *mut c_void,
                d_q_ptr2,
                q.len(),
                HipMemcpyKind::DeviceToHost,
            );
            if rc != 0 {
                return Err(hip_error(rc));
            }
            let rc = hipMemcpy(
                sx.as_mut_ptr() as *mut c_void,
                d_sx_ptr2,
                sx_bytes,
                HipMemcpyKind::DeviceToHost,
            );
            if rc != 0 {
                return Err(hip_error(rc));
            }
        }
        drop(st);
        Ok((gemm_i8(self, &q, m)?, sx))
    }
}

impl tela_core::convrot::Int8Matmul for GpuConvRotWeights {
    fn matmul(&self, q: &[i8], m: usize) -> Result<Vec<i32>, String> {
        gemm_i8(self, q, m)
    }

    fn fused(&self, x: &[f32], m: usize) -> Option<Result<(Vec<i32>, Vec<f32>), String>> {
        (self.scratch.text_pipeline && !self.plain && self.k % 256 == 0)
            .then(|| self.fused_forward(x, m))
    }
}







#[repr(C)]
struct MemoryStatusEx {
    length: u32,
    memory_load: u32,
    total_phys: u64,
    avail_phys: u64,
    total_page_file: u64,
    avail_page_file: u64,
    total_virtual: u64,
    avail_virtual: u64,
    avail_extended_virtual: u64,
}

extern "system" {
    fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
}

/// Physical RAM Windows reports as available, in bytes (0 when unavailable).
pub fn host_available_bytes() -> u64 {
    let mut status = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok == 0 {
        0
    } else {
        status.avail_phys
    }
}

/// `(free, total)` device memory right now, straight from the runtime.
pub fn vram_info() -> (u64, u64) {
    let (mut free, mut total) = (0usize, 0usize);
    let rc = unsafe { hipMemGetInfo(&mut free, &mut total) };
    if rc != 0 {
        return (0, 0);
    }
    (free as u64, total as u64)
}

/// Log the VRAM delta between two sample points, for diagnosing "is anything on the GPU".
pub fn vram_mark(label: &str) {
    let (free, total) = vram_info();
    println!(
        "  [vram] {label}: {} MiB in use of {} MiB",
        (total.saturating_sub(free)) / 1048576,
        total / 1048576
    );
}


extern "C" {
    fn hip_ada_norm(
        h: *mut c_void,
        residual: *const c_void,
        gate: *const std::os::raw::c_float,
        eps: std::os::raw::c_float,
        weight: *const c_void,
        shift: *const std::os::raw::c_float,
        scale: *const std::os::raw::c_float,
        rows: c_int,
        cols: c_int,
        mod_index: *const c_int,
    ) -> c_int;
    fn hip_swiglu(gate: *const c_void, up: *const c_void, out: *mut c_void, n: i64) -> c_int;
    fn hip_gated_residual(
        h: *mut c_void,
        branch: *const c_void,
        gate: *const std::os::raw::c_float,
        rows: c_int,
        cols: c_int,
        mod_index: *const c_int,
    ) -> c_int;
}

/// On-device AdaNorm: optional gated residual, then `bf16(rmsnorm(h)*w*(1+scale)+shift)`.
///
/// `h`, `residual` and `weight` are bf16 rows; everything stays on the device.
pub fn device_ada_norm(
    h: &mut DeviceBuffer,
    residual: Option<&DeviceBuffer>,
    gate: Option<&DeviceBuffer>,
    eps: f32,
    weight: &DeviceBuffer,
    shift: &DeviceBuffer,
    scale: &DeviceBuffer,
    rows: usize,
    cols: usize,
    mod_index: Option<&DeviceBuffer>,
) -> Result<(), String> {
    let rc = unsafe {
        hip_ada_norm(
            h.ptr,
            residual.map_or(std::ptr::null(), |b| b.ptr as *const c_void),
            gate.map_or(std::ptr::null(), |b| b.ptr as *const std::os::raw::c_float),
            eps,
            weight.ptr,
            shift.ptr as *const std::os::raw::c_float,
            scale.ptr as *const std::os::raw::c_float,
            rows as c_int,
            cols as c_int,
            mod_index.map_or(std::ptr::null(), |m| m.ptr as *const c_int),
        )
    };
    if rc != 0 {
        return Err(format!("hip_ada_norm failed: {rc}"));
    }
    Ok(())
}

/// On-device `bf16(silu(gate) * up)`.
pub fn device_swiglu(gate: &DeviceBuffer, up: &DeviceBuffer, out: &mut DeviceBuffer, n: usize) -> Result<(), String> {
    let rc = unsafe { hip_swiglu(gate.ptr, up.ptr, out.ptr, n as i64) };
    if rc != 0 {
        return Err(format!("hip_swiglu failed: {rc}"));
    }
    Ok(())
}

/// On-device gated residual `h += branch * gate`, bf16 rounded.
pub fn device_gated_residual(
    h: &mut DeviceBuffer,
    branch: &DeviceBuffer,
    gate: &DeviceBuffer,
    rows: usize,
    cols: usize,
    mod_index: Option<&DeviceBuffer>,
) -> Result<(), String> {
    let rc = unsafe {
        hip_gated_residual(
            h.ptr,
            branch.ptr,
            gate.ptr as *const std::os::raw::c_float,
            rows as c_int,
            cols as c_int,
            mod_index.map_or(std::ptr::null(), |m| m.ptr as *const c_int),
        )
    };
    if rc != 0 {
        return Err(format!("hip_gated_residual failed: {rc}"));
    }
    Ok(())
}

extern "C" {
    fn hip_attn(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        rows: c_int,
        heads: c_int,
        head_dim: c_int,
        scale: std::os::raw::c_float,
    ) -> c_int;
}

/// Unmasked attention over the packed rows: `out = softmax(q k^T / sqrt(d)) v`, bf16.
pub fn device_attn(
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    out: &mut DeviceBuffer,
    rows: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<(), String> {
    // The tiled kernel needs head_dim 128 (four dims per lane); anything else keeps the
    // legacy per-row kernel.
    let rc = unsafe {
        if head_dim == 128 {
            hip_attn_flash(
                q.ptr,
                k.ptr,
                v.ptr,
                out.ptr,
                rows as c_int,
                heads as c_int,
                head_dim as c_int,
                scale,
            )
        } else {
            hip_attn(
                q.ptr,
                k.ptr,
                v.ptr,
                out.ptr,
                rows as c_int,
                heads as c_int,
                head_dim as c_int,
                scale,
            )
        }
    };
    if rc != 0 {
        return Err(format!("hip_attn failed: {rc}"));
    }
    Ok(())
}

/// Legacy per-row attention, kept for parity tests of the tiled kernel.
pub fn device_attn_legacy(
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    out: &mut DeviceBuffer,
    rows: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<(), String> {
    let rc = unsafe {
        hip_attn(q.ptr, k.ptr, v.ptr, out.ptr, rows as c_int, heads as c_int, head_dim as c_int, scale)
    };
    if rc != 0 {
        return Err(format!("hip_attn legacy failed: {rc}"));
    }
    Ok(())
}

extern "C" {
    fn hip_qk_norm_rope(
        x: *mut c_void,
        weight: *const c_void,
        cos: *const std::os::raw::c_float,
        sin: *const std::os::raw::c_float,
        eps: std::os::raw::c_float,
        rows: c_int,
        heads: c_int,
        rot_dim: c_int,
    ) -> c_int;
}

/// In-place per-head RMSNorm + split-half RoPE on `q` or `k` (bf16, device memory).
pub fn device_qk_norm_rope(
    x: &mut DeviceBuffer,
    weight: &DeviceBuffer,
    cos: &DeviceBuffer,
    sin: &DeviceBuffer,
    eps: f32,
    rows: usize,
    heads: usize,
    rot_dim: usize,
) -> Result<(), String> {
    let rc = unsafe {
        hip_qk_norm_rope(
            x.ptr,
            weight.ptr,
            cos.ptr as *const std::os::raw::c_float,
            sin.ptr as *const std::os::raw::c_float,
            eps,
            rows as c_int,
            heads as c_int,
            rot_dim as c_int,
        )
    };
    if rc != 0 {
        return Err(format!("hip_qk_norm_rope failed: {rc}"));
    }
    Ok(())
}

extern "C" {
    fn hip_convrot_epilogue(
        acc: *const c_int,
        sx: *const std::os::raw::c_float,
        sw: *const std::os::raw::c_float,
        bias: *const std::os::raw::c_float,
        out: *mut c_void,
        m: c_int,
        n: c_int,
    ) -> c_int;
}

/// Rescale int32 accumulators into a bf16 device buffer, all on the device.
pub fn device_epilogue(
    acc: &DeviceBuffer,
    sx: &DeviceBuffer,
    sw: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    out: &mut DeviceBuffer,
    m: usize,
    n: usize,
) -> Result<(), String> {
    let rc = unsafe {
        hip_convrot_epilogue(
            acc.ptr as *const c_int,
            sx.ptr as *const std::os::raw::c_float,
            sw.ptr as *const std::os::raw::c_float,
            bias.map_or(std::ptr::null(), |b| b.ptr as *const std::os::raw::c_float),
            out.ptr,
            m as c_int,
            n as c_int,
        )
    };
    if rc != 0 {
        return Err(format!("hip_convrot_epilogue failed: {rc}"));
    }
    Ok(())
}

impl GpuConvRotWeights {
    /// Multiply already quantized rows, leaving the int32 accumulators on the device.
    pub fn matmul_to_device(&self, x: &DeviceBuffer, sx: &DeviceBuffer, m: usize) -> Result<DeviceBuffer, String> {
        let kernel = GemmKernel::Wmma.native();
        let m_pad = kernel.projection_rows(m);
        if x.bytes < m_pad * self.k {
            return Err("short quantized GEMM input".into());
        }
        let acc = DeviceBuffer::new(m_pad * self.n * std::mem::size_of::<i32>())?;
        let _ = sx;
        let rc = unsafe {
            kernel.launcher()(
                x.ptr,
                self.codes.ptr,
                acc.ptr,
                m_pad as c_int,
                self.n as c_int,
                self.k as c_int,
            )
        };
        if rc != 0 {
            return Err(hip_error(rc));
        }
        Ok(acc)
    }
}

extern "C" {
    fn hip_convrot_prepare_bf16(
        x: *const c_void,
        h: *const f64,
        xr: *mut f64,
        m: c_int,
        k: c_int,
        q: *mut c_void,
        sx: *mut std::os::raw::c_float,
        events: *const *mut c_void,
        queued: c_int,
    ) -> c_int;
}

/// Quantize bf16 activations per row without the Hadamard rotation (plain-weight path).
pub fn prepare_bf16_plain(
    x: &DeviceBuffer,
    q: &mut DeviceBuffer,
    sx: &mut DeviceBuffer,
    m: usize,
    k: usize,
) -> Result<(), String> {
    prepare_plain_rows(x,0,q,sx,m,k)
}
fn prepare_plain_rows(
    x: &DeviceBuffer,
    first: usize,
    q: &mut DeviceBuffer,
    sx: &mut DeviceBuffer,
    m: usize,
    k: usize,
) -> Result<(), String> {
    let skip = first.checked_mul(k).ok_or("plain input offset overflow")?;
    let n = m.checked_mul(k).ok_or("plain input shape overflow")?;
    if n == 0
        || m > c_int::MAX as usize
        || k > c_int::MAX as usize
        || (x.bytes / 2).saturating_sub(skip) < n
        || q.bytes < n
        || sx.bytes / 4 < m
    {
        return Err("invalid plain BF16 input or workspace".into());
    }
    let rc = unsafe {
        hip_quantize_rows_plain_bf16(
            x.ptr.cast::<u16>().add(skip).cast(),
            q.ptr,
            sx.ptr,
            m as c_int,
            k as c_int,
        )
    };
    if rc != 0 {
        return Err(hip_error(rc));
    }
    Ok(())
}

/// Rotate with the supplied dense matrix and quantize resident bf16 activations.
pub fn prepare_bf16(
    x: &DeviceBuffer,
    xr: &mut DeviceBuffer,
    q: &mut DeviceBuffer,
    sx: &mut DeviceBuffer,
    hadamard: &DeviceBuffer,
    m: usize,
    k: usize,
) -> Result<(), String> {
    prepare_rotated_bf16(x, xr, q, sx, Some(hadamard), m, k, None)
}

/// Fast transform for the fixed `(H4/2)^⊗4` basis used by the DiT.
pub fn prepare_bf16_h4(
    x: &DeviceBuffer,
    xr: &mut DeviceBuffer,
    q: &mut DeviceBuffer,
    sx: &mut DeviceBuffer,
    m: usize,
    k: usize,
) -> Result<(), String> {
    prepare_rotated_bf16(x, xr, q, sx, None, m, k, None)
}

fn prepare_rotated_bf16(
    x: &DeviceBuffer,
    xr: &mut DeviceBuffer,
    q: &mut DeviceBuffer,
    sx: &mut DeviceBuffer,
    hadamard: Option<&DeviceBuffer>,
    m: usize,
    k: usize,
    events: Option<&events::Events<3>>,
) -> Result<(), String> {
    prepare_image_rows(x, 0, xr, q, sx, hadamard, m, k, events, false)
}

/// The queued form is restricted to a single tiled image block, whose
/// weights and scratch are live through the caller's final device wait.
#[allow(clippy::too_many_arguments)]
fn prepare_image_rows(
    x: &DeviceBuffer,
    first: usize,
    xr: &mut DeviceBuffer,
    q: &mut DeviceBuffer,
    sx: &mut DeviceBuffer,
    hadamard: Option<&DeviceBuffer>,
    m: usize,
    k: usize,
    events: Option<&events::Events<3>>,
    queued: bool,
) -> Result<(), String> {
    let skip = first.checked_mul(k).ok_or("ConvRot offset overflow")?;
    let n = m.checked_mul(k).ok_or("ConvRot shape overflow")?;
    if n == 0
        || m > c_int::MAX as usize
        || k > c_int::MAX as usize
        || k % 256 != 0
        || (x.bytes / 2).saturating_sub(skip) < n
        || xr.bytes / 8 < n
        || q.bytes < n
        || sx.bytes / 4 < m
        || hadamard.is_some_and(|h| h.bytes < 256 * 256 * 8)
    {
        return Err(format!(
            "invalid bf16 ConvRot shape or buffer size for {m}x{k}"
        ));
    }
    let rc = unsafe {
        hip_convrot_prepare_bf16(
            x.ptr.cast::<u16>().add(skip).cast(),
            hadamard.map_or(std::ptr::null(), |h| h.ptr as *const f64),
            xr.ptr as *mut f64,
            m as c_int,
            k as c_int,
            q.ptr,
            sx.ptr as *mut std::os::raw::c_float,
            events.map_or(std::ptr::null(), |e| e.ptr()),
            i32::from(queued),
        )
    };
    if rc != 0 {
        return Err(format!("hip_convrot_prepare_bf16 failed: {rc}"));
    }
    Ok(())
}

extern "C" {
    fn hip_split3(qkv: *const c_void, q: *mut c_void, k: *mut c_void, v: *mut c_void, rows: c_int, inner: c_int) -> c_int;
    fn hip_copy_bf16(src: *const c_void, dst: *mut c_void, n: i64) -> c_int;
}

/// Split `[rows, 3*inner]` into three `[rows, inner]` device buffers.
pub fn device_split3(
    qkv: &DeviceBuffer,
    q: &mut DeviceBuffer,
    k: &mut DeviceBuffer,
    v: &mut DeviceBuffer,
    rows: usize,
    inner: usize,
) -> Result<(), String> {
    let rc = unsafe { hip_split3(qkv.ptr, q.ptr, k.ptr, v.ptr, rows as c_int, inner as c_int) };
    if rc != 0 {
        return Err(format!("hip_split3 failed: {rc}"));
    }
    Ok(())
}

/// bf16 device-to-device copy.
pub fn device_copy(src: &DeviceBuffer, dst: &mut DeviceBuffer, n: usize) -> Result<(), String> {
    if n > src.bytes / 2 || n > dst.bytes / 2 { return Err("short BF16 copy buffer".into()); }
    if n == 0 { return Ok(()); }
    let rc = unsafe { hip_copy_bf16(src.ptr, dst.ptr, n as i64) };
    if rc != 0 {
        return Err(format!("hip_copy_bf16 failed: {rc}"));
    }
    Ok(())
}

extern "C" {
    fn hip_split2(src: *const c_void, a: *mut c_void, b: *mut c_void, rows: c_int, w: c_int) -> c_int;
}

/// Split `[rows, 2*w]` into two `[rows, w]` device buffers.
pub fn device_split2(
    src: &DeviceBuffer,
    a: &mut DeviceBuffer,
    b: &mut DeviceBuffer,
    rows: usize,
    w: usize,
) -> Result<(), String> {
    let rc = unsafe { hip_split2(src.ptr, a.ptr, b.ptr, rows as c_int, w as c_int) };
    if rc != 0 {
        return Err(format!("hip_split2 failed: {rc}"));
    }
    Ok(())
}




#[cfg(test)]
mod lds_guard;

#[cfg(all(test, tela_gfx1030))]
mod dot4_tests;
