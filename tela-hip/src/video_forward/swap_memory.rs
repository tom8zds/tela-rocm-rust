//! Explicit Swap-only admission. No preloading, adapters or CFG branches.
use super::*;
use crate::dev_block::{FFN, HEADS, INNER};
use tela_core::remake::SWAP_KNOTS;

// The extra guard is in addition to VIDEO_RESERVE, even on low-memory cards.
pub(super) fn extra_guard(setting: Option<&str>, arch: &str) -> Result<Option<usize>> {
    let mib = match setting {
        None | Some("off") => return Ok(None),
        Some("compact") => 0,
        Some(value) => value
            .strip_prefix("compact+")
            .and_then(|n| n.parse::<usize>().ok())
            .ok_or("TELA_SWAP_MEMORY expects off, compact or compact+<extra MiB>")?,
    };
    if arch != "gfx1100" {
        return Err("compact Swap memory requires gfx1100".into());
    }
    let extra = mib.checked_mul(1 << 20).ok_or("Swap guard overflow")?;
    VIDEO_RESERVE
        .checked_add(extra)
        .ok_or("Swap reserve overflow")?;
    Ok(Some(extra))
}

struct SwapPlan {
    plan: VideoPlan,
    budget: VideoMemory,
    keep: usize,
    cold_bytes: u64,
    reload_bytes: u64,
}

impl VideoMemory {
    fn swap_plan(
        model: &VideoDit,
        rows: usize,
        attention: VideoAttention,
        execution: VideoExecution,
        free: usize,
        extra: usize,
    ) -> Result<SwapPlan> {
        if execution.preset != crate::video_execution::VideoPreset::Default
            || execution.lora_block_bytes != 0
            || execution.step_cache != StepCache::Off
        {
            return Err(
                "compact Swap memory requires default execution without adapters or cache".into(),
            );
        }
        execution.validate_model(model)?;
        let payloads = block_payloads(model)?;
        let slot = slot_capacity(&payloads);
        let payloads = payloads.map(|n| n as u64);
        let available = free
            .checked_sub(extra)
            .ok_or("insufficient Swap guard capacity")?;
        // Prefer 4096 for equal residency. Only trade additional launches for
        // fewer reloads. Explicit TELA_VIDEO_CHUNK (including off) still wins.
        let tiles: &[usize] = match execution.chunk {
            Chunk::Auto => &[4096, 2048, 1024],
            Chunk::Fixed(ref n) => std::slice::from_ref(n),
        };
        // Dense CK still attends to every row. Query its native layout once,
        // independently of the projection tile. K and V occupy the dead Q.
        let ck_bytes = if attention == VideoAttention::KitchenInt8Tiled {
            Some(
                crate::video_kitchen::Kernel::DenseTiled
                    .plan(rows, HEADS, Packing::Kv)?
                    .0,
            )
        } else {
            None
        };
        let mut best = None;
        for &tile in tiles {
            let mut plan = VideoPlan::new(rows, tile)?;
            // The generic shared floor includes INT8 packing even for BF16.
            // Swap never changes attention between steps. FC1 also covers
            // tiled QKV, and stream_tile bounds FP32 embed/head projections.
            if let Some(bytes) = ck_bytes {
                plan = plan
                    .with_workspace(bytes.max(execution.panel_bytes()), Packing::Kv)
                    .reuse_packed_v();
            } else {
                let packed = match attention {
                    VideoAttention::Bf16 => 0,
                    VideoAttention::Bf16Wmma => rows.next_multiple_of(32) * INNER * 2,
                    VideoAttention::Int8 => plan.shared,
                    _ => return Err("unsupported compact Swap attention".into()),
                };
                plan.shared = (plan.tile * 2 * FFN * 2)
                    .max(packed)
                    .max(execution.panel_bytes());
                if attention == VideoAttention::Int8
                    || (attention == VideoAttention::Bf16Wmma && execution.reuse_v)
                {
                    plan = plan.reuse_packed_v();
                }
            }
            let budget = Self::planned(slot, plan);
            let Some(keep) = budget.resident_blocks(available, None) else {
                continue;
            };
            if best.as_ref().is_none_or(|b: &SwapPlan| keep > b.keep) {
                // First traversal loads all 50. The streamed block is dropped
                // after each forward, including the final block of a step.
                best = Some(SwapPlan {
                    plan,
                    budget,
                    keep,
                    cold_bytes: payloads.iter().sum(),
                    reload_bytes: payloads[keep..].iter().sum::<u64>()
                        * (SWAP_KNOTS.len() - 2) as u64,
                });
            }
            if keep == BLOCKS {
                break;
            }
        }
        best.ok_or_else(|| {
            format!("insufficient Swap VRAM for workspace and one block ({rows} rows)")
        })
    }
}

impl BlockCache {
    pub(super) fn planned_swap(
        rows: usize,
        model: &VideoDit,
        attention: VideoAttention,
        execution: VideoExecution,
        setting: Option<&str>,
        capacity: impl FnOnce() -> (u64, u64),
    ) -> Result<Self> {
        let execution = swap::swap_execution(execution, attention)?;
        execution.validate_model(model)?;
        let Some(extra) = extra_guard(setting, env!("TELA_COMPILED_ARCH"))? else {
            return Self::planned(rows, model, attention, None, execution, 0, false, capacity);
        };
        let (free, total) = capacity();
        if free > total {
            return Err("inconsistent Swap VRAM capacity".into());
        }
        let free = usize::try_from(free).map_err(|_| "Swap VRAM capacity overflow")?;
        let SwapPlan {
            plan,
            budget,
            keep,
            cold_bytes,
            reload_bytes,
        } = VideoMemory::swap_plan(model, rows, attention, execution, free, extra)?;
        eprintln!(
            "Swap compact: free={} MiB reserve={} MiB working={} B retaining={keep}/{BLOCKS} slot={} MiB attention={attention:?} rows={rows} tile={} cold={cold_bytes} B reload={reload_bytes} B",
            free >> 20, (VIDEO_RESERVE + extra) >> 20, budget.working_bytes, budget.slot_bytes >> 20, plan.tile
        );
        Ok(Self {
            limit: keep,
            slot_policy: "swap_compact",
            free_at_plan: free,
            attention,
            execution,
            plan: Some(plan),
            ..Self::default()
        })
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use tela_core::video::{Projection, LINEARS};
    use VideoAttention::{Bf16, Bf16Wmma, Int8};

    const FREE: usize = 16205 << 20;
    const SLOT: usize = 196 << 20;
    const PAYLOAD: u64 = 205_220_352;

    pub(in crate::video_forward) fn model() -> VideoDit {
        VideoDit {
            root: String::new(),
            layers: (0..BLOCKS)
                .flat_map(|_| {
                    LINEARS.map(|(_, n, k)| Projection {
                        prefix: String::new(),
                        n,
                        k,
                        group: 256,
                        rank: 32,
                    })
                })
                .collect(),
            groups: Default::default(),
            ranks: Default::default(),
        }
    }

    pub(in crate::video_forward) fn execution() -> VideoExecution {
        VideoExecution {
            reuse_v: true,
            kernel: crate::video_int4::Kernel::Rank4x4,
            ..Default::default()
        }
    }

    #[test]
    fn opt_in_and_original_planning() -> Result<()> {
        assert_eq!(extra_guard(None, "gfx1100")?, None);
        assert_eq!(extra_guard(Some("off"), "gfx1100")?, None);
        assert_eq!(extra_guard(Some("compact"), "gfx1100")?, Some(0));
        assert_eq!(
            extra_guard(Some("compact+1536"), "gfx1100")?,
            Some(1536 << 20)
        );
        assert!(extra_guard(Some("compact"), "gfx1201").is_err());
        for setting in [
            "",
            "compact+",
            "compact+-1",
            "compact+18446744073709551615",
            "compact+17592186044415",
        ] {
            assert!(extra_guard(Some(setting), "gfx1100").is_err());
        }
        for (rows, tile, work) in [(23525, 23552, 4_483_244_032), (15797, 15808, 3_185_659_392)] {
            let base = VideoMemory::for_attention(&model(), rows, Bf16, FREE, None, execution())?;
            assert_eq!((base.tile_rows, base.working_bytes), (tile, work));
            assert_eq!(base.resident_blocks(FREE, None), Some(50));
            let fixed = VideoExecution {
                chunk: Chunk::Fixed(0),
                ..execution()
            };
            let pinned = VideoMemory::swap_plan(&model(), rows, Bf16, fixed, FREE, 0)?;
            assert_eq!(
                (pinned.plan.tile, pinned.budget.working_bytes),
                (tile, work)
            );
        }
        Ok(())
    }

    #[test]
    fn swap_entry_preserves_default_and_combines_dense_ck_with_guard() -> Result<()> {
        use tela_core::remake::{Remake, SwapCondition, SwapTiming};
        let model = model();
        let timing = SwapTiming::new(736, 1312, 39)?;
        let grid = timing.grid();
        assert_eq!(
            (grid.frames, grid.audio_ticks, timing.output_samples()),
            (39, 65, 52000)
        );
        for (mp, rows, full, scratch, working, smallest) in [
            (
                None,
                23525,
                4_483_244_032,
                1_355_300_864,
                2_181_672_960,
                2_040_431_840,
            ),
            (
                Some(0.28),
                15797,
                3_185_659_392,
                1_022_246_912,
                1_753_429_760,
                1_554_965_600,
            ),
        ] {
            let plan = Remake::plan(grid, 50, mp, &[(3328, 2496)])?;
            let inputs = plan.inputs().map(|c| vec![0.5; c.rows() * 96]).collect();
            let fixed = SwapCondition::new(
                plan.condition(inputs, 12345)?,
                vec![0.25; grid.audio_ticks * 64],
            )?;
            let layout = fixed.visual().plan();
            assert_eq!(layout.rows(), rows);
            assert_eq!((layout.sheets().len(), layout.sheets()[0].rows()), (1, 713));
            assert_eq!(fixed.steps().len() * BLOCKS, 300);
            for step in fixed.steps() {
                assert!(std::ptr::eq(step.visual, fixed.visual()));
                assert_eq!(step.visual.patches().len(), (rows - 11496) * 96);
                assert_eq!(step.audio.len(), 65 * 64);
                assert!((step.audio[0] - 0.25 * (4. - 3. * step.sigma.video)).abs() < 1e-6);
            }
            let admit = |mode, setting, free: usize| {
                BlockCache::planned_swap(layout.rows(), &model, mode, execution(), setting, || {
                    (free as u64, 16 << 30)
                })
            };
            for setting in [None, Some("off")] {
                let base = admit(Bf16, setting, FREE)?;
                let plan = base.plan.unwrap();
                assert_eq!((base.attention, base.execution), (Bf16, execution()));
                assert_eq!((base.slot_policy, base.limit), ("standard", 50));
                assert_eq!(
                    (plan.tile, working_bytes(plan)),
                    (rows.next_multiple_of(64), full)
                );
                assert!(!plan.reuse_v);
                assert_eq!(plan.ck_packing, Packing::Separate);
                assert!(admit(Bf16, setting, VIDEO_RESERVE).is_err());
            }
            if env!("TELA_COMPILED_ARCH") != "gfx1100" {
                continue;
            }
            let ck = VideoAttention::KitchenInt8Tiled;
            let guarded = Some("compact+1536");
            // The two opt-ins are independent. CK alone keeps the standard
            // planner, while compact alone keeps scalar BF16 and its live V.
            let ck_only = admit(ck, None, FREE)?;
            assert_eq!((ck_only.slot_policy, ck_only.attention), ("standard", ck));
            assert_eq!(working_bytes(ck_only.plan.unwrap()), working);
            let memory_only = admit(Bf16, guarded, FREE)?;
            assert_eq!(
                (memory_only.attention, memory_only.execution),
                (Bf16, execution())
            );
            assert!(!memory_only.plan.unwrap().reuse_v);
            let cache = admit(ck, guarded, FREE)?;
            let plan = cache.plan.unwrap();
            assert_eq!((cache.attention, cache.execution.rope_name()), (ck, "wave"));
            assert_eq!(cache.execution.step_cache, StepCache::Off);
            assert_eq!((cache.slot_policy, cache.limit), ("swap_compact", 50));
            assert_eq!(
                (plan.tile, plan.ck_packing, plan.reuse_v),
                (4096, Packing::Kv, true)
            );
            assert_eq!((plan.bytes(), working_bytes(plan)), (scratch, working));
            let reserve = (2048 + 1536) << 20;
            assert!(working + cache.limit * SLOT + reserve <= FREE);
            let pressure = admit(ck, Some("compact+2560"), FREE)?;
            assert_eq!(
                (pressure.plan.unwrap().tile, pressure.limit),
                if mp.is_none() { (2048, 48) } else { (4096, 50) }
            );
            // One byte below a single streaming slot must fail even at tile 1024.
            let min = reserve + smallest + SLOT;
            let streamed = admit(ck, guarded, min)?;
            assert_eq!((streamed.limit, streamed.plan.unwrap().tile), (0, 1024));
            assert!(admit(ck, guarded, min - 1).is_err());
            assert!(admit(ck, Some("compact"), min - 1).is_ok());
            assert!(admit(ck, guarded, (16 << 30) + 1).is_err());
            assert!(admit(VideoAttention::KitchenSolTiled, guarded, FREE).is_err());
        }
        Ok(())
    }

    #[test]
    fn compact_workspaces_and_first_load() -> Result<()> {
        for (rows, mode, shared, scratch, work) in [
            (23525, Bf16, 234_881_024, 1_692_942_336, 2_519_314_432),
            (23525, Bf16Wmma, 337_641_472, 1_458_061_312, 2_284_433_408),
            (23525, Int8, 517_070_848, 1_637_490_688, 2_463_862_784),
            (15797, Bf16, 234_881_024, 1_248_870_400, 1_980_053_248),
            (15797, Bf16Wmma, 234_881_024, 1_022_246_912, 1_753_429_760),
            (15797, Int8, 347_074_560, 1_134_440_448, 1_865_623_296),
        ] {
            let p = VideoMemory::swap_plan(&model(), rows, mode, execution(), FREE, 1536 << 20)?;
            assert_eq!(
                (p.plan.tile, p.plan.reuse_v, p.plan.shared),
                (4096, mode != Bf16, shared)
            );
            assert_eq!(
                (p.budget.scratch_bytes, p.budget.working_bytes),
                (scratch, work)
            );
            assert_eq!((p.keep, p.budget.slot_bytes), (50, SLOT));
            assert_eq!((p.cold_bytes, p.reload_bytes), (50 * PAYLOAD, 0));
            assert!(work + 50 * SLOT + VIDEO_RESERVE + (1536 << 20) <= FREE);
            assert!(stream_tile(rows, shared)? as usize * HIDDEN * 4 <= shared);
        }
        Ok(())
    }

    #[test]
    fn compact_before_streaming_and_exact_limits() -> Result<()> {
        let plan =
            |free, extra| VideoMemory::swap_plan(&model(), 23525, Bf16, execution(), free, extra);
        let extra = 2048 << 20;
        let p = plan(FREE, extra)?;
        assert_eq!((p.plan.tile, p.keep), (2048, 50));
        let floor = VIDEO_RESERVE + extra + 2_262_532_096; // 1024 rows
        let full = floor + 50 * SLOT;
        let p = plan(full, extra)?;
        assert_eq!((p.plan.tile, p.keep), (1024, 50));
        for (free, keep) in [(full - 1, 48), (floor + 42 * SLOT, 41), (floor + SLOT, 0)] {
            let p = plan(free, extra)?;
            assert_eq!(p.keep, keep);
            assert_eq!(p.cold_bytes, 50 * PAYLOAD);
            assert_eq!(p.reload_bytes, 5 * (50 - keep as u64) * PAYLOAD);
            assert!(p.budget.working_bytes + (keep + 1) * SLOT + VIDEO_RESERVE + extra <= free);
        }
        for free in [0, extra - 1, extra + VIDEO_RESERVE, floor, floor + SLOT - 1] {
            assert!(plan(free, extra).is_err());
        }
        assert!(plan(FREE, usize::MAX).is_err());
        Ok(())
    }

    #[test]
    fn fixed_tile_and_mixed_tail_cost() -> Result<()> {
        let mut model = model();
        model.layers.last_mut().unwrap().rank = 16;
        let saved = 2 * 16 * (14336 + 5376);
        let fixed = VideoExecution {
            chunk: Chunk::Fixed(4096),
            reuse_v: false,
            ..execution()
        };
        let p = VideoMemory::swap_plan(&model, 23525, Bf16Wmma, fixed, 13000 << 20, 0)?;
        assert_eq!((p.plan.tile, p.plan.reuse_v), (4096, false));
        assert_eq!(p.budget.working_bytes, 2_284_433_408 + 23552 * INNER * 2);
        assert_eq!(p.keep, 42);
        assert_eq!(p.cold_bytes, 50 * PAYLOAD - saved);
        assert_eq!(p.reload_bytes, 5 * (8 * PAYLOAD - saved));
        Ok(())
    }

    #[test]
    fn panel_floor_and_invalid_shapes() -> Result<()> {
        let mut exec = VideoExecution {
            kernel: crate::video_int4::Kernel::PanelsQS,
            ..execution()
        };
        let plan = |rows, mode, exec| VideoMemory::swap_plan(&model(), rows, mode, exec, FREE, 0);
        assert_eq!(plan(1, Bf16, exec)?.plan.shared, 77_070_336);
        // WMMA pads V to 32 even when the block plan rounds rows up to 64.
        assert_eq!(plan(20033, Bf16Wmma, exec)?.plan.shared, 20064 * INNER * 2);
        assert!(plan(23525, VideoAttention::KitchenSolTiled, exec).is_err());
        for rows in [0, 65536, usize::MAX] {
            assert!(plan(rows, Bf16, exec).is_err());
        }
        exec.chunk = Chunk::Fixed(usize::MAX);
        assert!(plan(23525, Int8, exec).is_err());
        exec.lora_block_bytes = usize::MAX;
        assert!(plan(23525, Bf16, exec).is_err());
        Ok(())
    }
}
