//! Swap-only counters. The existing Euler readback closes each wall interval.
//! Load and forward calls can enqueue work or block on earlier work. Neither
//! their host durations nor the sparse device events partition the step.
use super::*;
use crate::video_timing::Capture;
use serde_json::{json, Value};
use std::time::Duration;
use tela_core::remake::{Remake, SwapTiming};

fn micros(time: Duration) -> Option<u128> {
    let us = time.as_micros();
    (us > 0).then_some(us)
}

#[derive(Default)]
struct Calls {
    load: Duration,
    forward: Duration,
    loads: usize,
    forwards: usize,
}

impl Calls {
    fn step(
        self,
        number: usize,
        wall: Duration,
        hits: usize,
        hip: Option<Value>,
        vram: (u64, u64),
    ) -> Value {
        let (free, total) = vram;
        // Swap has no adapters. Do not export unused LoRA counters as data.
        let hip = hip.map(|mut sample| {
            if let Some(fields) = sample.as_object_mut() {
                fields.remove("lora_ms");
            }
            sample
        });
        json!({
            "step":number, "wall_us":micros(wall), "blocks":self.forwards,
            "loads":self.loads, "hits":hits, "reloads":if number == 1 {0} else {self.loads},
            "load_host_us":micros(self.load), "forward_host_us":micros(self.forward),
            "hip_sample":hip,
            "vram_after":(total > 0 && free <= total).then(|| json!({"free_bytes":free,"total_bytes":total})),
        })
    }
}

pub(super) struct Trace {
    start: Instant,
    init: Duration,
    through_readback: Duration,
    capture: Option<Capture>,
    mark: Instant,
    calls: Calls,
    hits: usize,
    steps: Vec<Value>,
}

impl Trace {
    pub(super) fn new(start: Instant, cache: &BlockCache, rows: usize) -> Self {
        let init = start.elapsed();
        let capture = cache.plan.and_then(|plan| {
            (std::env::var_os("TELA_BLOCK_TRACE").is_none()
                && std::env::var_os("TELA_SYNC_BLOCK").is_none())
            .then(|| Capture::create(rows, plan.tile, false))
        });
        Self {
            start,
            init,
            through_readback: Duration::ZERO,
            capture,
            mark: start,
            calls: Calls::default(),
            hits: 0,
            steps: Vec::with_capacity(PREFIX),
        }
    }
    pub(super) fn observe(&mut self, event: BlockEvent) {
        match event {
            BlockEvent::Load | BlockEvent::Forward => self.mark = Instant::now(),
            BlockEvent::Loaded => {
                self.calls.load += self.mark.elapsed();
                self.calls.loads += 1;
            }
            BlockEvent::Forwarded => {
                self.calls.forward += self.mark.elapsed();
                self.calls.forwards += 1;
            }
        }
    }
    pub(super) fn readback(&mut self, i: usize, wall: Duration, cache: &BlockCache) {
        self.through_readback = self.start.elapsed();
        let hip = self
            .capture
            .as_ref()
            .and_then(|c| c.collect(i + 1, wall.as_secs_f64() * 1000.));
        let calls = std::mem::take(&mut self.calls);
        self.steps
            .push(calls.step(i + 1, wall, cache.hits - self.hits, hip, crate::vram_info()));
        self.hits = cache.hits;
    }
    pub(super) fn finish(
        self,
        input: &SwapInput<'_>,
        cache: &BlockCache,
        model: &VideoDit,
        memory: Option<&str>,
    ) -> Result<Value> {
        let config = configuration(
            input.timing,
            input.condition.visual().plan(),
            input.seed,
            cache,
            model,
            memory,
        )?;
        Ok(report(config, self.init, self.through_readback, self.steps))
    }
}

fn configuration(
    timing: SwapTiming,
    plan: &Remake,
    seed: u64,
    cache: &BlockCache,
    model: &VideoDit,
    memory: Option<&str>,
) -> Result<Value> {
    let g = timing.grid();
    let workspace = cache.plan.ok_or("missing Swap workspace plan")?;
    let execution = cache.execution;
    let extra = swap_memory::extra_guard(memory, env!("TELA_COMPILED_ARCH"))?;
    let payloads = block_payloads(model)?;
    let layout = json!({
        "target_size":[g.width,g.height], "frames":timing.frames(), "sampling_frames":g.frames,
        "fps":24, "audio_ticks":g.audio_ticks, "encoder_steps":timing.encoder_steps(),
        "audio_samples":timing.output_samples(), "target_rows":g.target_rows(), "text_rows":plan.text(),
        "guide_size":plan.guide().size(), "guide_rows":plan.guide().rows(),
        "sheet_rows":plan.sheets().iter().map(|s| s.rows()).collect::<Vec<_>>(), "joint_rows":plan.rows(),
    });
    let memory = json!({
        "policy":cache.slot_policy, "free_bytes":cache.free_at_plan,
        "reserve_bytes":VIDEO_RESERVE + extra.unwrap_or(0),
        "auto_chunk":execution.chunk == Chunk::Auto, "tile_rows":workspace.tile,
        "working_bytes":working_bytes(workspace), "scratch_bytes":workspace.bytes(),
        "slot_bytes":slot_capacity(&payloads), "keep":cache.limit,
        "first_payload_bytes":payloads.iter().sum::<usize>(),
        "reload_payload_bytes_per_step":payloads[cache.limit..].iter().sum::<usize>(),
    });
    Ok(json!({
        "arch":env!("TELA_COMPILED_ARCH"), "dit":"viggle-remake-swap-int4", "text_encoder":"qwen-int8",
        "seed":seed, "cfg":1, "sampler":"euler", "knots":SWAP_KNOTS, "forced_audio":true,
        "attention":cache.attention.name(), "video_rope":execution.rope_name(), "video_gemm":execution.gemm_name(),
        "ck_packing":workspace.ck_packing.name(), "reuse_v":workspace.reuse_v,
        "layout":layout, "memory":memory,
    }))
}

fn report(config: Value, init: Duration, wall: Duration, steps: Vec<Value>) -> Value {
    json!({
        "type":"remake-swap-timing-v1", "stage":"timing", "video_render":false,
        "evaluations":steps.len(), "full_evaluations":FULL, "blocks_per_step":BLOCKS,
        "config":config, "init_host_us":micros(init), "prefix_wall_us":micros(wall), "steps":steps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video_forward::swap_memory::tests::{execution, model};

    #[test]
    fn timing_report_matches_offline_fixture() -> Result<()> {
        if env!("TELA_COMPILED_ARCH") != "gfx1100" {
            return Ok(());
        }
        let model = model();
        let timing = SwapTiming::new(736, 1312, 39)?;
        for (mp, extra, keep, rows) in [
            (None, 1536, 50, 23525),
            (Some(0.28), 1536, 50, 15797),
            (None, 2560, 48, 23525),
        ] {
            let plan = Remake::plan(timing.grid(), 50, mp, &[(3328, 2496)])?;
            let mode = VideoAttention::KitchenInt8Tiled;
            let setting = format!("compact+{extra}");
            let cache = BlockCache::planned_swap(
                plan.rows(),
                &model,
                mode,
                execution(),
                Some(&setting),
                || (16205 << 20, 16 << 30),
            )?;
            let config = configuration(timing, &plan, 12345, &cache, &model, Some(&setting))?;
            assert_eq!(config["layout"]["joint_rows"], rows);
            assert_eq!(config["memory"]["keep"], keep);
            let steps = [0, keep]
                .into_iter()
                .enumerate()
                .map(|(i, hits)| {
                    let loads = BLOCKS - hits;
                    let calls = Calls {
                        loads,
                        forwards: BLOCKS,
                        load: Duration::from_millis(100 * loads as u64),
                        forward: Duration::from_millis(1000),
                    };
                    let hip = json!({
                        "layers":[0,24,49], "step":i+1, "layer_ms":[2100.,2000.,1900.],
                        "base_ms":[1000.,900.,800.], "attention_ms":[600.,500.,400.], "lora_ms":[0.,0.,0.]
                    });
                    calls.step(i+1, Duration::from_secs([150,130][i]), hits, Some(hip), (3000 << 20,16 << 30))
                })
                .collect();
            let actual = report(
                config,
                Duration::from_secs(2),
                Duration::from_secs(283),
                steps,
            );
            assert_eq!(actual["steps"][1]["reloads"], BLOCKS - keep);
            assert_eq!(actual["steps"][1]["load_host_us"].is_null(), keep == 50);
            if rows == 23525 && keep == 50 {
                let fixture = include_str!("../../../../benchmarks/swap/timing_fixture.json");
                assert_eq!(
                    serde_json::to_string_pretty(&actual).unwrap(),
                    fixture.trim()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn unavailable_observations_stay_null() {
        let step = Calls::default().step(1, Duration::ZERO, 0, None, (0, 0));
        for key in [
            "wall_us",
            "load_host_us",
            "forward_host_us",
            "hip_sample",
            "vram_after",
        ] {
            assert!(step.get(key).unwrap().is_null());
        }
    }
}
