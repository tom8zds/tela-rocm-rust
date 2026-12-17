//! Render-thread device allocations and checked, typed host transfers.
use crate::measure::timed;
use crate::{
    hipFree, hipHostFree, hipHostMalloc, hipMalloc, hipMemcpy, hip_error, HipMemcpyKind,
    VramBudget, VramTracker,
};
use bytemuck::{NoUninit, Pod};
use std::ffi::c_void;

fn check_range(capacity: usize, offset: usize, bytes: usize) -> Result<(), String> {
    if offset > capacity || bytes > capacity - offset {
        return Err(format!(
            "transfer of {bytes} bytes at {offset} exceeds {capacity}-byte buffer"
        ));
    }
    Ok(())
}

/// Copies at least this large are staged through page-locked memory.
const STAGE_COPY_MIN: usize = 4 << 20;

thread_local! {
    static STAGE: std::cell::RefCell<Option<PinnedBuffer>> =
        const { std::cell::RefCell::new(None) };
}

/// Release the current render thread's reusable host transfer buffer.
pub fn release_staging() {
    STAGE.with(|cell| *cell.borrow_mut() = None);
}

/// Run `f` with a page-locked staging buffer of at least `bytes`, reused per thread.
fn with_pinned<R>(bytes: usize, f: impl FnOnce(*mut c_void) -> R) -> Result<R, String> {
    STAGE.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.as_ref().map(|p| p.bytes < bytes).unwrap_or(true) {
            *slot = None;
            *slot = Some(timed(|c| &mut c.pinned_alloc, || PinnedBuffer::new(bytes))?);
        }
        Ok(f(slot.as_ref().unwrap().ptr))
    })
}

/// Owned allocation on the render thread. The raw pointer deliberately keeps
/// this handle and its owning model local to the thread using the HIP stream.
/// ```compile_fail
/// fn send(buf:tela_hip::DeviceBuffer){ std::thread::spawn(move ||drop(buf)); }
/// ```
pub struct DeviceBuffer {
    pub(crate) ptr: *mut c_void,
    pub(crate) bytes: usize,
    tracker: Option<VramTracker>,
}

impl DeviceBuffer {
    /// Allocate without budget accounting (small scratch buffers, tests).
    pub fn new(bytes: usize) -> Result<Self, String> {
        Self::alloc(bytes, None)
    }

    /// Allocate under a budget: refuses up front when it would eat into the reserve.
    pub fn with_budget(budget: &VramBudget, bytes: usize) -> Result<Self, String> {
        let want = bytes as u64;
        if !budget.can_fit(want) {
            return Err(format!(
                "VRAM budget exceeded: want {:.1} MiB, available {:.1} MiB \
                 (total {:.1} MiB, reserve {:.1} MiB, in use {:.1} MiB)",
                want as f64 / 1048576.0,
                budget.available() as f64 / 1048576.0,
                budget.total as f64 / 1048576.0,
                budget.reserve as f64 / 1048576.0,
                budget.tracker.used_bytes() as f64 / 1048576.0,
            ));
        }
        Self::alloc(bytes, Some(budget.tracker.clone()))
    }

    fn alloc(bytes: usize, tracker: Option<VramTracker>) -> Result<Self, String> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        #[cfg(test)]
        crate::measure::device_allocation();
        let rc = timed(
            |c| &mut c.device_alloc,
            || unsafe { hipMalloc(&mut ptr, bytes) },
        );
        if rc != 0 {
            return Err(hip_error(rc));
        }
        if let Some(t) = &tracker {
            t.add(bytes as u64);
        }
        Ok(Self {
            ptr,
            bytes,
            tracker,
        })
    }

    /// Upload a slice whose representation has no uninitialized bytes.
    pub fn upload<T: NoUninit>(data: &[T]) -> Result<Self, String> {
        let buf = Self::new(std::mem::size_of_val(data))?;
        buf.write_slice(0, data)?;
        Ok(buf)
    }

    /// Copy a fully initialized CPU slice without our extra staging copy.
    /// hipMemcpy accepts either pageable or pinned source memory. The reader
    /// cannot regain mutable access until this synchronous call has returned.
    pub(crate) fn upload_direct(data: &[u8]) -> Result<Self, String> {
        let mut buffer = Self::new(data.len())?;
        buffer.write_direct(data)?;
        Ok(buffer)
    }

    /// Copy from a reader slot into a reusable device buffer. The synchronous
    /// default-stream transfer finishes before the reader can refill its slot.
    pub(crate) fn write_direct(&mut self, data: &[u8]) -> Result<(), String> {
        check_range(self.bytes, 0, data.len())?;
        if data.is_empty() {
            return Ok(());
        }
        let rc = timed(
            |c| &mut c.copy_h2d,
            || unsafe {
                hipMemcpy(
                    self.ptr,
                    data.as_ptr().cast(),
                    data.len(),
                    HipMemcpyKind::HostToDevice,
                )
            },
        );
        if rc != 0 {
            return Err(hip_error(rc));
        }
        Ok(())
    }

    /// Offsets use bytes for consistency with safetensors and HIP.
    pub fn write_slice<T: NoUninit>(&self, offset: usize, data: &[T]) -> Result<(), String> {
        self.write_at(offset, bytemuck::cast_slice(data))
    }
    pub fn write_at(&self, offset: usize, data: &[u8]) -> Result<(), String> {
        let bytes = data.len();
        check_range(self.bytes, offset, bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        let dst = unsafe { self.ptr.cast::<u8>().add(offset).cast() };
        let copy = |src| {
            timed(
                |c| &mut c.copy_h2d,
                || unsafe { hipMemcpy(dst, src, bytes, HipMemcpyKind::HostToDevice) },
            )
        };
        let rc = if bytes >= STAGE_COPY_MIN {
            with_pinned(bytes, |pinned| {
                timed(
                    |c| &mut c.pinned_stage,
                    || unsafe {
                        std::ptr::copy_nonoverlapping(data.as_ptr(), pinned.cast::<u8>(), bytes);
                    },
                );
                copy(pinned)
            })?
        } else {
            copy(data.as_ptr().cast())
        };
        if rc != 0 {
            return Err(hip_error(rc));
        }
        Ok(())
    }

    /// Any bit pattern must be valid, including for the last partial transfer.
    /// ```compile_fail
    /// fn invalid(buf:&tela_hip::DeviceBuffer) { let _=buf.download(&mut [false]); }
    /// ```
    pub fn download<T: Pod>(&self, out: &mut [T]) -> Result<(), String> {
        self.download_at(0, out)
    }
    pub fn download_at<T: Pod>(&self, offset: usize, out: &mut [T]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(out);
        check_range(self.bytes, offset, bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        let rc = unsafe {
            hipMemcpy(
                out.as_mut_ptr().cast(),
                self.ptr.cast::<u8>().add(offset).cast(),
                bytes,
                HipMemcpyKind::DeviceToHost,
            )
        };
        if rc != 0 {
            return Err(hip_error(rc));
        }
        Ok(())
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { hipFree(self.ptr) };
            if let Some(t) = &self.tracker {
                t.sub(self.bytes as u64);
            }
        }
    }
}

/// Page-locked host memory. Copies from here are DMA'd straight to the device, which is
/// several times faster than copying out of ordinary pageable memory.
pub struct PinnedBuffer {
    ptr: *mut c_void,
    bytes: usize,
}

impl PinnedBuffer {
    pub fn new(bytes: usize) -> Result<Self, String> {
        if bytes == 0 || bytes > isize::MAX as usize {
            return Err("invalid pinned allocation size".into());
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { hipHostMalloc(&mut ptr, bytes, 0) };
        if rc != 0 || ptr.is_null() {
            return Err(format!("hipHostMalloc({bytes}) failed: {rc}"));
        }
        // Public access through as_mut_slice must never expose uninitialized memory.
        unsafe {
            std::ptr::write_bytes(ptr.cast::<u8>(), 0, bytes);
        }
        Ok(Self { ptr, bytes })
    }

    pub fn ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.bytes) }
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { hipHostFree(self.ptr) };
        }
    }
}

impl DeviceBuffer {
    /// Upload straight out of page-locked host memory.
    pub fn upload_pinned(src: &PinnedBuffer, bytes: usize) -> Result<Self, String> {
        check_range(src.bytes, 0, bytes)?;
        let buf = Self::new(bytes)?;
        let rc = unsafe { hipMemcpy(buf.ptr, src.ptr, bytes, HipMemcpyKind::HostToDevice) };
        if rc != 0 {
            return Err(hip_error(rc));
        }
        Ok(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checked_byte_ranges() {
        for (cap, off, n) in [
            (0, 0, 0),
            (4, 0, 4),
            (4, 4, 0),
            (4, 3, 1),
            (usize::MAX, usize::MAX, 0),
        ] {
            assert!(check_range(cap, off, n).is_ok());
        }
        for (cap, off, n) in [
            (4, 5, 0),
            (4, 3, 2),
            (4, usize::MAX, 2),
            (usize::MAX, 1, usize::MAX),
        ] {
            assert!(check_range(cap, off, n).is_err());
        }
    }
    #[test]
    #[ignore = "requires an idle ROCm device"]
    fn typed_transfer_bounds() -> Result<(), String> {
        crate::select_device(0)?;
        let buf = DeviceBuffer::upload(&[1u32, 2, 3, 4])?;
        buf.write_slice(4, &[5u32, 6])?;
        let mut got = [0u32; 3];
        buf.download_at(4, &mut got)?;
        assert_eq!(got, [5, 6, 4]);
        assert!(buf.write_at(usize::MAX, &[1]).is_err());
        assert!(buf.download_at(5, &mut got).is_err());
        let pin = PinnedBuffer::new(16)?;
        assert!(DeviceBuffer::upload_pinned(&pin, 17).is_err());
        Ok(())
    }
}
