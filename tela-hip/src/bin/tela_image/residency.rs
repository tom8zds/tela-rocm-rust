//! Phase transitions and cache admission for a single image render worker.
//! HostCache and TierCache keep their separate eviction policies.
use super::{ram::HostCache, session::Result, DevBlockWeights};
use serde_json::{json, Value};
use std::path::Path;
use tela_hip::{
    dev_block::ImagePlan,
    tier_cache::{CacheStats, TierCache},
    vae_gpu::GpuVae,
    VramBudget,
};

const GIB: usize = 1 << 30;
pub(super) enum Phase {
    Reference,
    Text,
    Sampling(ImagePlan, usize),
    Decode,
}
impl Phase {
    fn space(&self, warm_vae: bool) -> usize {
        match self {
            Self::Reference => 2 * GIB,
            Self::Text => 3 * GIB,
            Self::Sampling(plan, extra) => plan.bytes() + GIB + extra,
            Self::Decode if warm_vae => GIB,
            Self::Decode => 3 * GIB,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Sweep {
    pub plan: ImagePlan,
    pub extra: usize,
    pub steps: usize,
    pub blocks: usize,
    pub device_bytes: usize,
    pub disk_bytes: usize,
    pub limit: Option<usize>,
}
impl Sweep {
    /// Compare the same live budget with and without the proposed extra
    /// payload. Scratch is already allocated and must not be charged twice.
    pub(super) fn preserves_slots(
        self,
        free: usize,
        used: usize,
        reserve: usize,
        extra: usize,
    ) -> bool {
        if self.extra != 0 || free < extra {
            return false;
        }
        let Ok(before) = self.budget(free, used, reserve) else {
            return false;
        };
        let Ok(after) = (Self { extra, ..self }).budget(free - extra, used, reserve) else {
            return false;
        };
        let slots = |n: usize| self.blocks.min(n / self.device_bytes);
        slots(after) > 0 && slots(before) == slots(after)
    }
    pub(super) fn budget(&self, free: usize, used: usize, reserve: usize) -> Result<usize> {
        if self.device_bytes == 0 {
            return Err("empty image DiT block".into());
        }
        // Scratch is already allocated. Credit live blocks once and retain
        // the same VAE headroom used by the original image sampler.
        let margin = reserve.saturating_sub(3 * GIB);
        let available = free.saturating_add(used).saturating_sub(margin);
        if let Some(limit) = self.limit {
            let working = Phase::Sampling(self.plan, self.extra).space(false);
            if limit.saturating_sub(working) < self.device_bytes {
                return Err("VRAM budget is too small for this image size".into());
            }
            Ok(available.min(limit - working))
        } else {
            Ok(available)
        }
    }
}

pub(super) struct Memory {
    pub host: HostCache,
    blocks: TierCache<usize, DevBlockWeights>,
    vae: Option<GpuVae>,
    pub resident: bool,
}

#[derive(Default)]
pub(super) struct Counters {
    read_bytes: u64,
    text_hits: u64,
    projection_wait: std::time::Duration,
    text_io: super::text_stream::Stats,
    ref_misses: u64,
    condition_misses: u64,
    prompts: u64,
    refs: u64,
    conditions: u64,
    canvases: u64,
    blocks: CacheStats,
}
impl Memory {
    pub fn new(host: HostCache, resident: bool) -> Self {
        Self {
            host,
            blocks: TierCache::new(0, 0),
            vae: None,
            resident,
        }
    }
    pub fn refresh(&mut self) {
        self.host.refresh(self.blocks.host_used());
        self.blocks.set_host_limit(self.host.spare());
    }
    pub fn release(&mut self) {
        self.blocks.clear();
        self.vae = None;
        self.host.clear();
        tela_hip::release_staging();
    }
    pub fn host_bytes(&self) -> usize {
        self.blocks.host_used()
    }
    pub fn device_bytes(&self) -> usize {
        self.blocks.vram_used()
    }
    pub fn enter(&mut self, phase: Phase) {
        if matches!(phase, Phase::Decode) && !self.resident {
            self.blocks.clear();
            return;
        }
        if self.blocks.vram_used() == 0 && self.vae.is_none() {
            return;
        }
        let need = phase.space(self.vae.is_some());
        let mut free = tela_hip::vram_info().0 as usize;
        if free < need && self.vae.take().is_some() {
            free = tela_hip::vram_info().0 as usize;
        }
        // Re-evaluate headroom after dropping the decoder: reloading it
        // needs the cold decode budget, even if it was warm on entry.
        let shortfall = phase.space(self.vae.is_some()).saturating_sub(free);
        if shortfall != 0 {
            self.blocks
                .set_vram_budget(self.blocks.vram_used().saturating_sub(shortfall));
        }
    }
    pub fn sampling(
        &mut self,
        budget: &VramBudget,
        sweep: Sweep,
    ) -> Result<&mut TierCache<usize, DevBlockWeights>> {
        let bytes = sweep.budget(
            budget.live().0 as usize,
            self.blocks.vram_used(),
            budget.reserve as usize,
        )?;
        if sweep.steps > 1 {
            let streamed = sweep.blocks.saturating_sub(bytes / sweep.device_bytes);
            self.host.reserve_streamed(streamed, sweep.disk_bytes);
        }
        self.blocks.set_vram_budget(bytes);
        self.blocks.set_host_limit(self.host.spare());
        Ok(&mut self.blocks)
    }
    pub fn decoder(&mut self, path: &Path, layers: usize) -> Result<&GpuVae> {
        self.enter(Phase::Decode);
        if self.vae.is_some() {
            super::log("vae_cache=hit");
        }
        if self.vae.is_none() {
            self.vae = Some(super::load_vae(path, layers)?);
        }
        Ok(self.vae.as_ref().unwrap())
    }
    pub fn counters(&self) -> Counters {
        Counters {
            read_bytes: self.host.read_bytes,
            text_hits: self.host.hits,
            projection_wait: self.host.projection_wait,
            text_io: self.host.text_io,
            ref_misses: self.host.reference_misses,
            condition_misses: self.host.condition_misses,
            prompts: self.host.prompt_hits,
            refs: self.host.reference_hits,
            conditions: self.host.condition_hits,
            canvases: self.host.canvas_hits,
            blocks: self.blocks.stats(),
        }
    }
    pub fn report(&self, before: &Counters) -> Value {
        let ram = &self.host;
        let stats = self.blocks.stats();
        let blocks = before.blocks;
        json!({
            "host_budget_bytes":ram.limit,"host_effective_bytes":ram.effective,
            "host_resident_bytes":ram.used()+self.blocks.host_used(),
            "text_weight_bytes":ram.text_bytes,"prompt_bytes":ram.prompt_bytes,
            "dit_host_bytes":self.blocks.host_used(),"dit_vram_bytes":self.blocks.vram_used(),
            "vae_resident":self.vae.is_some(),"text_file_read_bytes":ram.read_bytes.saturating_sub(before.read_bytes),
            "text_reader":if ram.read_bytes>before.read_bytes || ram.hits>before.text_hits {
                ram.text_io.last_mode.map(|mode|format!("{mode:?}").to_ascii_lowercase())
            } else {None},
            "text_producer_us":ram.text_io.read.saturating_sub(before.text_io.read).as_micros(),
            "text_reused_buffer_bytes":ram.text_io.reused.saturating_sub(before.text_io.reused),
            "text_allocations":ram.text_io.allocations.saturating_sub(before.text_io.allocations),
            "text_seeks":ram.text_io.seeks.saturating_sub(before.text_io.seeks),
            "text_prefetch_wait_us":ram.projection_wait.saturating_sub(before.projection_wait).as_micros(),
            "text_ram_hit_bytes":ram.hits.saturating_sub(before.text_hits),"prompt_hits":ram.prompt_hits.saturating_sub(before.prompts),
            "reference_bytes":ram.reference_bytes,"edit_condition_bytes":ram.condition_bytes,
            "canvas_bytes":ram.canvas_bytes,"canvas_hits":ram.canvas_hits.saturating_sub(before.canvases),
            "reference_hits":ram.reference_hits.saturating_sub(before.refs),"reference_misses":ram.reference_misses.saturating_sub(before.ref_misses),
            "edit_condition_hits":ram.condition_hits.saturating_sub(before.conditions),"edit_condition_misses":ram.condition_misses.saturating_sub(before.condition_misses),
            "dit_vram_hits":stats.vram_hits.saturating_sub(blocks.vram_hits),
            "dit_host_hits":stats.host_hits.saturating_sub(blocks.host_hits),
            "dit_bypasses":stats.bypasses.saturating_sub(blocks.bypasses),"dit_vram_budget":self.blocks.vram_budget(),
            "dit_disk_loads":stats.source_loads.saturating_sub(blocks.source_loads),
            "dit_host_evictions":stats.host_evictions.saturating_sub(blocks.host_evictions),
            "dit_demotions":stats.demotions.saturating_sub(blocks.demotions)
        })
    }
    pub fn log_usage(&self) {
        let ram = &self.host;
        super::log(format!("ram_cache used={} limit={} effective={} te={} prompts={} dit={} reference={} edit_conditions={}",
        ram.used()+self.host_bytes(),ram.limit,ram.effective,ram.text_bytes,ram.prompt_bytes,self.host_bytes(),ram.reference_bytes,ram.condition_bytes));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn auto_sweep_never_trades_a_cached_block_for_workspace() {
        let plan = ImagePlan::new(18232, true)
            .unwrap()
            .chunk("auto")
            .unwrap()
            .with_attention(tela_hip::dev_block::Attention::Bf16Wmma, true);
        let bytes = super::super::block_payload(true);
        let shape = tela_hip::edit_gpu::SweepShape::new(1912, 340, 192, 50).unwrap();
        let mut s = Sweep {
            plan,
            extra: 0,
            steps: 6,
            blocks: 50,
            device_bytes: bytes,
            disk_bytes: 0,
            limit: Some(12 * GIB),
        };
        let extra = shape.compact().extra_bytes();
        assert!(s.preserves_slots(15 * GIB, 0, 6 * GIB, extra));
        assert!(!s.preserves_slots(15 * GIB, 0, 6 * GIB, shape.extra_bytes()));
        assert!(!s.preserves_slots(extra - 1, 10 * GIB, 6 * GIB, extra));
        s.limit = None;
        for resident in [0, 24, 47] {
            let used = resident * bytes;
            let free = 3 * GIB + 48 * bytes - used;
            assert!(!s.preserves_slots(free + extra - 1, used, 6 * GIB, extra));
            assert!(s.preserves_slots(free + extra, used, 6 * GIB, extra));
        }
        assert!(!s.preserves_slots(GIB, 0, 6 * GIB, extra));
    }
    #[test]
    fn image_phase_budget() {
        let mut sweep = Sweep {
            plan: ImagePlan::new(2060, false).unwrap(),
            extra: 0,
            steps: 6,
            blocks: 50,
            device_bytes: 200 << 20,
            disk_bytes: 180 << 20,
            limit: None,
        };
        assert_eq!(sweep.budget(4 * GIB, 8 * GIB, 6 * GIB).unwrap(), 9 * GIB);
        assert_eq!(sweep.budget(GIB, 0, 6 * GIB).unwrap(), 0);
        let scratch = Phase::Sampling(sweep.plan, sweep.extra).space(false);
        sweep.limit = Some(scratch + sweep.device_bytes - 1);
        assert!(sweep.budget(16 * GIB, 0, 6 * GIB).is_err());
        sweep.limit = Some(scratch + sweep.device_bytes);
        assert_eq!(
            sweep.budget(16 * GIB, 0, 6 * GIB).unwrap(),
            sweep.device_bytes
        );
        // Switching the scratch layout must reach both warm-session eviction
        // and the explicit --vram-budget calculation before we allocate.
        sweep.plan = ImagePlan::new(2060, true).unwrap();
        let compact = Phase::Sampling(sweep.plan, sweep.extra).space(false);
        assert!(compact < scratch);
        assert_eq!(
            sweep.budget(16 * GIB, 0, 6 * GIB).unwrap(),
            sweep.device_bytes + scratch - compact
        );
        let extra = 192 << 20;
        sweep.extra = extra;
        assert_eq!(
            sweep.budget(16 * GIB, 0, 6 * GIB).unwrap(),
            sweep.device_bytes + scratch - compact - extra
        );
        sweep.limit = Some(compact + extra + sweep.device_bytes - 1);
        assert!(sweep.budget(16 * GIB, 0, 6 * GIB).is_err());
        let free_after_drop = 2 * GIB;
        assert_eq!(
            Phase::Decode.space(false).saturating_sub(free_after_drop),
            GIB
        );
        assert_eq!(Phase::Decode.space(true), GIB);
        assert_eq!(Phase::Decode.space(false), 3 * GIB);
    }
    #[test]
    fn counters_are_request_local_and_release_is_safe() {
        let host = HostCache::from_args(&["--ram-budget".into(), "1gb".into()], true).unwrap();
        let mut memory = Memory::new(host, true);
        memory.host.read_bytes = 123;
        memory.host.prompt_hits = 11;
        let before = memory.counters();
        memory.host.prompt_hits += 2;
        memory.host.read_bytes += 99;
        memory.host.text_io.last_mode = Some(super::super::text_stream::Mode::Ordered);
        assert_eq!(memory.report(&before)["text_reader"], "ordered");
        assert!(memory.report(&memory.counters())["text_reader"].is_null());
        assert_eq!(memory.report(&before)["text_file_read_bytes"], 99);
        assert_eq!(memory.report(&before)["prompt_hits"], 2);
        assert_eq!(memory.report(&Counters::default())["prompt_hits"], 13);
        memory.release();
        assert_eq!(memory.report(&before)["prompt_hits"], 0);
        assert_eq!(memory.report(&before)["host_resident_bytes"], 0);
    }
}
