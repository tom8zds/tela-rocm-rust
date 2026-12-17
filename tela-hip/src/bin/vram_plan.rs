//! VRAM budget report: what the planner will actually be able to load on this card.
//!
//! Demonstrates the two properties that matter on Windows:
//!   1. the reserve (default 512 MiB) is subtracted *before* anything is planned, so a
//!      load either fits cleanly or is refused, never silently spills to system memory;
//!   2. refusal is pre-flight — the allocation is never attempted, so the driver is not
//!      left in a half-state.
//!
//! Nothing here allocates more than a few hundred MiB.

use tela_hip::{DeviceBuffer, VramBudget, DEFAULT_RESERVE_BYTES};

fn mib(bytes: u64) -> f64 {
    bytes as f64 / 1048576.0
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let budget = VramBudget::query(None)?;

    println!("== device ==");
    println!("total VRAM      : {:8.1} MiB", mib(budget.total));
    println!("reserve         : {:8.1} MiB", mib(budget.reserve));
    println!("available       : {:8.1} MiB", mib(budget.available()));
    if budget.reserve == DEFAULT_RESERVE_BYTES {
        println!("(reserve is the default; override with TELA_VRAM_RESERVE_MB)");
    }

    // Shapes from the real image checkpoint.
    const DIT_BLOCK: u64 = 385 * 1024 * 1024; // qkv + out + fc1 + fc2, int8
    const TE_LAYER: u64 = 487 * 1024 * 1024; // text encoder layer, int8
    const IMAGE_VAE: u64 = 1086 * 1024 * 1024;

    println!("\n== what fits, reserve untouched ==");
    println!("DiT blocks (385 MiB each) : {}", budget.blocks_that_fit(DIT_BLOCK));
    println!("TE layers  (487 MiB each) : {}", budget.blocks_that_fit(TE_LAYER));
    println!(
        "image VAE  (1086 MiB)     : {}",
        if budget.can_fit(IMAGE_VAE) { "yes" } else { "no" }
    );

    // ---- proof: the budget refuses before the driver is asked -------------
    let over = budget.available() + 1024 * 1024;
    match DeviceBuffer::with_budget(&budget, over as usize) {
        Ok(_) => return Err("the budget allowed an allocation larger than it should".into()),
        Err(e) => println!("\nrefused (as designed): {e}"),
    }

    // ---- proof: accounting works on real allocations ----------------------
    println!("\n== accounting ==");
    let ceiling = budget.total - budget.reserve;
    let mut peak = 0u64;
    let mut held = Vec::new();
    for i in 0..4 {
        let buf = DeviceBuffer::with_budget(&budget, 256 * 1024 * 1024)?;
        peak = peak.max(budget.tracker.used_bytes());
        println!(
            "allocated buffer {i}: in use now {:6.1} MiB, still available {:8.1} MiB",
            mib(budget.tracker.used_bytes()),
            mib(budget.available())
        );
        held.push(buf);
    }
    println!(
        "\npeak in use: {:.1} MiB of a {:.1} MiB ceiling (reserve {:.1} MiB kept free): {}",
        mib(peak),
        mib(ceiling),
        mib(budget.reserve),
        if peak <= ceiling { "ok" } else { "RESERVE BREACHED" }
    );
    assert!(peak <= ceiling, "the reserve was eaten into");

    drop(held);
    println!(
        "after drop: in use {:.1} MiB, available {:.1} MiB",
        mib(budget.tracker.used_bytes()),
        mib(budget.available())
    );
    Ok(())
}
