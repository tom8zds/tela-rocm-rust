//! Two-tier weight cache: device (VRAM) over host memory over the checkpoint on disk.
//!
//! The pipeline streams the same weights many times (the DiT runs every block on every
//! sampling step), so where a weight set lives decides the wall clock:
//!
//! | tier | cost to use again |
//! |---|---|
//! | VRAM | HBM bandwidth, effectively free |
//! | host (pinned) | ~16 GB/s DMA, ~25 ms for a 400 MB block |
//! | checkpoint | disk read, ~275 ms for a 400 MB block |
//!
//! The cache keeps the hottest entries on the device up to a byte budget, demotes the rest
//! to host memory (bounded too, so the OS keeps room for its page cache), and only falls
//! back to the source when neither tier holds the entry. Eviction picks the entry with the
//! fewest uses, breaking ties by least-recent use: a cyclic sweep over more blocks than fit
//! then keeps a stable resident set instead of thrashing (plain LRU would evict block 0 for
//! block 22 and miss it again on the next step).

use std::collections::HashMap;
use std::hash::Hash;

struct Entry<V> {
    dev: Option<V>,
    host: Option<Vec<u8>>,
    bytes: usize,
    uses: u32,
    last: u64,
}

/// Counters for one run, so the caller can log what the policy actually did.
#[derive(Debug, Default, Clone, Copy)]
pub struct CacheStats {
    pub vram_hits: u64,
    pub host_hits: u64,
    pub source_loads: u64,
    pub demotions: u64,
    pub host_evictions: u64,
    pub prefetches: u64,
    pub prefetch_drops: u64,
    pub bypasses: u64,
}

pub struct TierCache<K, V> {
    vram_budget: usize,
    vram_used: usize,
    host_limit: usize,
    host_used: usize,
    entries: HashMap<K, Entry<V>>,
    /// Access counts for every key, resident or not (a "ghost" history).
    freq: HashMap<K, u32>,
    /// One slot for entries that were loaded but not admitted to the device tier.
    bypass: Option<(K, V)>,
    tick: u64,
    stats: CacheStats,
}

impl<K: Eq + Hash + Copy + std::fmt::Debug, V> TierCache<K, V> {
    pub fn new(vram_budget: usize, host_limit: usize) -> Self {
        Self {
            vram_budget,
            vram_used: 0,
            host_limit,
            host_used: 0,
            entries: HashMap::new(),
            freq: HashMap::new(),
            bypass: None,
            tick: 0,
            stats: CacheStats::default(),
        }
    }

    pub fn stats(&self) -> CacheStats {
        self.stats
    }

    pub fn vram_used(&self) -> usize {
        self.vram_used
    }

    pub fn host_used(&self) -> usize {
        self.host_used
    }

    pub fn host_limit(&self) -> usize {
        self.host_limit
    }

    /// Shrink (or grow) the device budget; shrinking demotes entries immediately.
    pub fn set_vram_budget(&mut self, bytes: usize) {
        self.vram_budget = bytes;
        while self.vram_used > self.vram_budget {
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| e.dev.is_some())
                .min_by_key(|(_, e)| (e.uses, e.last))
                .map(|(k, _)| *k);
            let Some(victim) = victim else { break };
            let e = self.entries.get_mut(&victim).unwrap();
            e.dev = None;
            self.vram_used -= e.bytes;
            self.stats.demotions += 1;
        }
    }

    /// The transient block used for a cache bypass is never a reusable entry.
    pub fn release_bypass(&mut self) {
        self.bypass = None;
    }

    pub fn set_host_limit(&mut self, bytes: usize) {
        self.host_limit = bytes;
        self.trim_host();
    }

    /// Is `key` currently usable without touching a lower tier?
    pub fn is_resident(&self, key: &K) -> bool {
        self.entries.get(key).map(|e| e.dev.is_some()).unwrap_or(false)
    }

    pub fn has_host_copy(&self, key: &K) -> bool {
        self.entries.get(key).is_some_and(|entry| entry.host.is_some())
    }

    pub fn vram_budget(&self) -> usize {
        self.vram_budget
    }

    /// Force `key` onto the device, loading it from the host tier or from the source.
    ///
    /// `host_load` is only called on a full miss; `dev_load` always is, and receives the
    /// bytes so the caller can build its device representation from either tier.
    /// Drop every cached byte, device and host. Called when a phase that owned the cache ends
    /// so the next phase (the VAE) starts from a clean VRAM budget.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.freq.clear();
        self.bypass = None;
        self.vram_used = 0;
        self.host_used = 0;
    }

    /// Admit a known source miss from a borrowed staging slot. Only usable
    /// during preloading, where no cache entry may be evicted or bypassed.
    pub fn preload_borrowed(
        &mut self,
        key: K,
        bytes: usize,
        source: &[u8],
        upload: impl FnOnce(&[u8]) -> V,
    ) -> Result<(), String> {
        if bytes == 0
            || source.is_empty()
            || self.is_resident(&key)
            || self.has_host_copy(&key)
            || bytes > self.vram_budget.saturating_sub(self.vram_used)
        {
            return Err("unexpected borrowed preload admission".into());
        }
        let value = upload(source);
        self.tick += 1;
        let uses = self.freq.entry(key).or_insert(0);
        *uses = uses.saturating_add(1);
        self.entries.insert(
            key,
            Entry {
                dev: Some(value),
                host: None,
                bytes,
                uses: *uses,
                last: self.tick,
            },
        );
        self.vram_used += bytes;
        self.stats.source_loads += 1;
        Ok(())
    }

    pub fn ensure(
        &mut self,
        key: K,
        bytes: usize,
        host_load: impl FnOnce() -> Vec<u8>,
        dev_load: impl FnOnce(Option<&[u8]>) -> V,
    ) -> Result<&mut V, String> {
        self.tick += 1;
        let tick = self.tick;
        let freq = {
            let f = self.freq.entry(key).or_insert(0);
            *f = f.saturating_add(1);
            *f
        };

        if self.entries.get(&key).map(|e| e.dev.is_some()).unwrap_or(false) {
            {
                let e = self.entries.get_mut(&key).unwrap();
                e.uses = freq;
                e.last = tick;
            }
            self.stats.vram_hits += 1;
            return Ok(self.entries.get_mut(&key).unwrap().dev.as_mut().unwrap());
        }

        let host_data = self.take_host(key);
        let data = match host_data {
            Some(d) => {
                self.stats.host_hits += 1;
                d
            }
            None => {
                self.stats.source_loads += 1;
                host_load()
            }
        };
        self.entries.remove(&key);

        // Compare completed visits. A miss at the beginning of a new sweep
        // already includes the current visit, but later residents do not.
        // Counting it here would evict an equally hot block on every step.
        let admit = if bytes > self.vram_budget {
            false
        } else if self.vram_used + bytes <= self.vram_budget {
            true
        } else {
            let coldest = self
                .entries
                .values()
                .filter(|e| e.dev.is_some())
                .map(|e| e.uses)
                .min()
                .unwrap_or(0);
            freq.saturating_sub(1) > coldest
        };

        if !admit {
            // The previous bypass is no longer in use. Free it before allocating
            // its replacement so the extra device slot is bounded to one block.
            self.release_bypass();
            let v = dev_load(Some(&data));
            self.keep_host(key, data, bytes, tick);
            self.stats.bypasses += 1;
            self.bypass = Some((key, v));
            return Ok(&mut self.bypass.as_mut().unwrap().1);
        }

        self.make_room(bytes)?;
        // Host copies are for entries that are *not* on the device: keeping one for every
        // resident entry would waste the host budget on bytes that are already fast to use
        // (a 50 x 400 MB sweep needs 31 host slots, not 50).
        let v = dev_load(Some(&data));
        self.vram_used += bytes;
        let entry = Entry { dev: Some(v), host: None, bytes, uses: freq, last: tick };
        self.entries.insert(key, entry);
        Ok(self.entries.get_mut(&key).unwrap().dev.as_mut().unwrap())
    }

    fn keep_host(&mut self, key: K, data: Vec<u8>, bytes: usize, tick: u64) {
        if self.host_used + data.len() > self.host_limit {
            self.stats.prefetch_drops += 1;
            return;
        }
        self.host_used += data.len();
        let len = data.len();
        self.entries
            .entry(key)
            .and_modify(|e| {
                if e.host.is_none() {
                    e.host = Some(data.clone());
                }
                e.bytes = bytes;
                e.last = tick;
            })
            .or_insert(Entry { dev: None, host: Some(data), bytes, uses: 0, last: tick });
        debug_assert_eq!(len, self.entries[&key].host.as_ref().unwrap().len());
    }

    /// Read `key` into the host tier ahead of time (no device allocation).
    pub fn prefetch(&mut self, key: K, host_load: impl FnOnce() -> Vec<u8>) {
        if let Some(e) = self.entries.get(&key) {
            if e.dev.is_some() || e.host.is_some() {
                return;
            }
        }
        if self.host_limit == 0 {
            return;
        }
        let data = host_load();
        if self.host_used + data.len() > self.host_limit {
            self.stats.prefetch_drops += 1;
            return;
        }
        self.host_used += data.len();
        self.stats.prefetches += 1;
        let bytes = data.len();
        self.entries
            .entry(key)
            .and_modify(|e| {
                e.host = Some(data.clone());
                e.bytes = bytes;
            })
            .or_insert(Entry { dev: None, host: Some(data), bytes, uses: 0, last: 0 });
    }

    /// Evict least-valuable device entries until `need` more bytes fit.
    fn make_room(&mut self, need: usize) -> Result<(), String> {
        if need > self.vram_budget {
            return Err(format!(
                "entry of {need} bytes exceeds the {} byte device budget",
                self.vram_budget
            ));
        }
        while self.vram_used + need > self.vram_budget {
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| e.dev.is_some())
                .min_by_key(|(_, e)| (e.uses, e.last))
                .map(|(k, _)| *k);
            let Some(victim) = victim else {
                return Err("no device entry left to evict".into());
            };
            let e = self.entries.get_mut(&victim).unwrap();
            e.dev = None;
            self.vram_used -= e.bytes;
            self.stats.demotions += 1;
        }
        Ok(())
    }

    /// Take the host copy out of the cache, keeping the accounting consistent.
    fn take_host(&mut self, key: K) -> Option<Vec<u8>> {
        let e = self.entries.get_mut(&key)?;
        let data = e.host.take()?;
        self.host_used -= data.len();
        Some(data)
    }

    fn trim_host(&mut self) {
        while self.host_used > self.host_limit {
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| e.host.is_some())
                .min_by_key(|(_, e)| (e.uses, e.last))
                .map(|(k, _)| *k);
            let Some(victim) = victim else { break };
            let e = self.entries.get_mut(&victim).unwrap();
            self.host_used -= e.host.as_ref().unwrap().len();
            e.host = None;
            self.stats.host_evictions += 1;
            if e.dev.is_none() {
                self.entries.remove(&victim);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cache(vram: usize, host: usize) -> TierCache<usize, usize> {
        TierCache::new(vram, host)
    }

    #[test]
    fn borrowed_preload_never_bypasses_or_owns_input() {
        let mut c = cache(10, 4);
        c.prefetch(0, || vec![9]);
        let mut input = vec![8];
        assert!(c
            .preload_borrowed(0, 5, &input, |_| unreachable!())
            .is_err());
        c.preload_borrowed(1, 5, &input, |b| b[0] as usize).unwrap();
        input[0] = 7;
        assert!(c
            .preload_borrowed(1, 5, &input, |_| unreachable!())
            .is_err());
        assert!(c
            .preload_borrowed(2, 6, &input, |_| unreachable!())
            .is_err());
        assert_eq!(
            *c.ensure(1, 5, || unreachable!(), |_| unreachable!())
                .unwrap(),
            8
        );
        assert_eq!(
            (
                c.vram_used(),
                c.host_used(),
                c.stats().source_loads,
                c.stats().bypasses
            ),
            (5, 1, 1, 0)
        );
    }

    #[test]
    fn cyclic_sweep_keeps_a_stable_resident_set() {
        // 10 blocks of 100 bytes, 4 fit: every step touches all 10.
        let mut c: TierCache<usize, usize> = cache(400, 2000);
        for _step in 0..6 {
            for b in 0..10 {
                c.ensure(b, 100, || vec![b as u8; 100], |_| b).unwrap();
            }
        }
        // The first four blocks stay resident; the rest are served from host memory and
        // must not evict them (admission control).
        let st = c.stats();
        assert_eq!(st.source_loads, 10, "host tier is not serving the misses");
        assert_eq!(c.vram_used(), 400);
        assert_eq!(st.vram_hits, 4 * 5, "resident set is rotating: {st:?}");
        assert!(st.bypasses > 0);
    }

    #[test]
    fn shrinking_a_warm_sweep_reads_each_displaced_block_only_once() {
        let mut c = cache(5000, 100);
        for _ in 0..7 {
            for i in 0..50 {
                c.ensure(i, 100, || vec![0; 100], |_| i).unwrap();
            }
        }
        c.set_vram_budget(4900);
        let before = c.stats();
        for _ in 0..6 {
            for i in 0..50 {
                c.ensure(i, 100, || vec![0; 100], |_| i).unwrap();
            }
        }
        let after = c.stats();
        assert_eq!(after.source_loads - before.source_loads, 1, "{after:?}");
        assert_eq!(after.host_hits - before.host_hits, 5);
        assert_eq!(after.vram_hits - before.vram_hits, 294);
        assert_eq!(after.demotions, before.demotions);
        c.set_vram_budget(5000);
        for i in 0..50 {
            c.ensure(i, 100, || panic!("warm weights lost"), |_| i).unwrap();
        }
        assert_eq!(c.host_used(), 0);
        assert_eq!(c.vram_used(), 5000);
    }

    #[test]
    fn cold_newcomer_does_not_evict_a_resident() {
        let mut c: TierCache<usize, usize> = cache(200, 1000);
        // Two sweeps warm blocks 0 and 1; the third pass must not disturb them.
        for _ in 0..3 {
            for b in 0..4 {
                c.ensure(b, 100, || vec![b as u8; 100], |_| b).unwrap();
            }
        }
        let st = c.stats();
        assert_eq!(st.vram_hits, 2 * 2, "warm entries were evicted: {st:?}");
        assert!(st.demotions <= 2, "demotions {} ", st.demotions);
        // Re-reading a bypassed block hits the host tier, not the source.
        c.ensure(3, 100, || panic!("host tier should hold block 3"), |_| 3).unwrap();
    }

    #[test]
    fn prefetch_fills_the_host_tier_only() {
        let mut c: TierCache<usize, usize> = cache(100, 300);
        c.prefetch(3, || vec![3u8; 100]);
        assert_eq!(c.host_used(), 100);
        assert_eq!(c.vram_used(), 0);
        c.ensure(3, 100, || panic!("prefetched"), |h| {
            assert_eq!(h.unwrap()[0], 3);
            3
        })
        .unwrap();
        assert_eq!(c.stats().prefetches, 1);
        assert_eq!(c.stats().source_loads, 0);
    }

    #[test]
    fn oversized_entry_bypasses_the_device_tier() {
        let mut c: TierCache<usize, usize> = cache(100, 0);
        c.ensure(1, 200, || vec![0u8; 200], |_| 1).unwrap();
        assert_eq!(c.vram_used(), 0);
        assert_eq!(c.stats().bypasses, 1);
    }

    #[test]
    fn host_limit_shrink_drops_copies_but_keeps_device_entries() {
        let mut c: TierCache<usize, usize> = cache(200, 400);
        for b in 0..2 {
            c.ensure(b, 100, || vec![b as u8; 100], |_| b).unwrap();
        }
        c.set_host_limit(0);
        assert_eq!(c.host_used(), 0);
        assert_eq!(c.vram_used(), 200);
    }
}
