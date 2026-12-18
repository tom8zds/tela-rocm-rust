//! Reproduce the original probe's constants with space for a full bottom tile.
//! The logical M stays unpadded. Any write past M is observable without using
//! an invalid GPU address, even if a whole extra block tile is written.
use super::{hip_error, DeviceBuffer, GemmKernel};

fn check(kernel: GemmKernel, m: usize, n: usize, k: usize) -> Result<(), String> {
    const CANARY: i32 = 0x5a6b7c8d;
    let capacity = m.div_ceil(64) * 64 * n;
    let q = DeviceBuffer::upload(&vec![3i8; m * k])?;
    let b = DeviceBuffer::upload(&vec![5i8; n * k])?;
    let mut host = vec![CANARY; capacity];
    let c = DeviceBuffer::upload(&host)?;
    let rc = unsafe { kernel.launcher()(q.ptr, b.ptr, c.ptr, m as i32, n as i32, k as i32) };
    if rc != 0 {
        return Err(hip_error(rc));
    }
    c.download(&mut host)?;
    let (result, guard) = host.split_at(m * n);
    let changed = guard.iter().filter(|&&v| v != CANARY).count();
    eprintln!(
        "{m}x{n}x{k} logical={} guard={} modified={changed}",
        result.len(),
        guard.len()
    );
    assert_eq!(changed, 0, "wrote past the last valid row");
    assert!(
        result.iter().all(|&v| v == 15 * k as i32),
        "expected 3 * 5 * K in every cell"
    );
    Ok(())
}

#[test]
#[ignore = "target GPU, guarded tail probe"]
fn lds_canary() -> Result<(), String> {
    check(GemmKernel::Lds, 76, 32, 64)?;
    check(GemmKernel::Lds, 2060, 1024, 64)?;
    check(GemmKernel::Lds, 2060, 21504, 64)
}

#[test]
#[ignore = "target GPU, guarded double-buffered tail probe"]
fn pipeline_canary() -> Result<(), String> {
    check(GemmKernel::Pipeline, 76, 64, 48)?;
    check(GemmKernel::Pipeline, 2060, 1024, 64)?;
    check(GemmKernel::Pipeline, 2060, 21504, 64)
}

#[cfg(tela_gfx1030)]
#[test]
#[ignore = "requires gfx1030"]
fn dot4_canary() -> Result<(), String> {
    crate::select_device(0)?;
    check(GemmKernel::Dot4, 76, 69, 35)?;
    check(GemmKernel::Dot4, 2060, 1024, 64)
}
