//! One payload budget for cached prompt conditions, original INT8 projections
//! and the DiT host tier. Active tensor buffers and file mappings are separate.
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

pub type Projection = Arc<Vec<i8>>;
const MIB: usize = 1024 * 1024;
const GIB: usize = 1024 * MIB;

#[cfg(windows)]
pub(super) fn available() -> Option<usize> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: m is initialized, correctly sized, and valid for this synchronous call.
    (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some(m.ullAvailPhys as usize)
}
#[cfg(not(windows))]
pub(super) fn available() -> Option<usize> {
    std::fs::read_to_string("/proc/meminfo")
        .ok()?
        .lines()
        .find_map(|l| l.strip_prefix("MemAvailable:"))?
        .split_whitespace()
        .next()?
        .parse::<usize>()
        .ok()?
        .checked_mul(1024)
}

pub(super) fn parse_limit(s: &str, free: usize) -> Result<usize, String> {
    let s = s.trim().to_ascii_lowercase();
    if s == "auto" {
        return Ok(free.saturating_sub(4 * GIB) / 2);
    }
    if s == "0" || s == "off" {
        return Ok(0);
    }
    for (suffix, unit) in [("gib", GIB), ("gb", GIB), ("mib", MIB), ("mb", MIB)] {
        if let Some(v) = s.strip_suffix(suffix) {
            if let Some(bytes) = v
                .trim()
                .parse::<usize>()
                .ok()
                .and_then(|n| n.checked_mul(unit))
            {
                return Ok(bytes);
            }
        }
    }
    Err("--ram-budget expects auto, 0, or an integer with mb/mib/gb/gib".into())
}

use tela_hip::edit_gpu::PictureFeatures;
pub type Key = [u8; 32];

enum Cached {
    Picture(Arc<PictureFeatures>),
    Canvas(Arc<Vec<f32>>),
    Condition(Arc<Vec<f32>>),
}
impl Cached {
    fn bytes(&self) -> usize {
        match self {
            Self::Picture(v) => v.bytes(),
            Self::Canvas(v) | Self::Condition(v) => v.len() * 4,
        }
    }
}

pub struct HostCache {
    pub limit: usize,
    pub effective: usize,
    pub text_bytes: usize,
    pub prompt_bytes: usize,
    pub read_bytes: u64,
    pub hits: u64,
    pub(super) text_io: super::text_stream::Stats,
    pub projection_wait: std::time::Duration,
    pub prompt_hits: u64,
    pub reference_hits: u64,
    pub reference_misses: u64,
    pub condition_hits: u64,
    pub condition_misses: u64,
    pub reference_bytes: usize,
    pub condition_bytes: usize,
    pub canvas_bytes: usize,
    pub canvas_hits: u64,
    edits: VecDeque<(Key, Cached)>,
    weights: HashMap<(usize, usize), Projection>,
    prompts: VecDeque<(Vec<u32>, Arc<Vec<f32>>)>,
}

impl HostCache {
    pub fn from_args(args: &[String], resident: bool) -> Result<Self, String> {
        let raw = match args.iter().position(|s| s == "--ram-budget") {
            Some(i) => args.get(i + 1).ok_or("--ram-budget needs a value")?.clone(),
            None => std::env::var("TELA_RAM_BUDGET")
                .ok()
                .or_else(|| {
                    std::env::var("TELA_HOST_TIER_MB")
                        .ok()
                        .map(|v| format!("{v}mb"))
                })
                .unwrap_or_else(|| String::from(if resident { "auto" } else { "0" })),
        };
        let limit = parse_limit(&raw, available().unwrap_or_default())?;
        Ok(Self::new(limit))
    }
    fn new(limit: usize) -> Self {
        Self {
            limit,
            effective: limit,
            text_bytes: 0,
            prompt_bytes: 0,
            read_bytes: 0,
            hits: 0,
            text_io: Default::default(),
            projection_wait: std::time::Duration::ZERO,
            prompt_hits: 0,
            reference_hits: 0,
            reference_misses: 0,
            condition_hits: 0,
            condition_misses: 0,
            reference_bytes: 0,
            condition_bytes: 0,
            canvas_bytes: 0,
            canvas_hits: 0,
            edits: VecDeque::new(),
            weights: HashMap::new(),
            prompts: VecDeque::new(),
        }
    }
    pub fn clear(&mut self) {
        *self = Self::new(self.limit);
    }
    pub fn used(&self) -> usize {
        self.text_bytes
            + self.prompt_bytes
            + self.reference_bytes
            + self.condition_bytes
            + self.canvas_bytes
    }
    pub fn spare(&self) -> usize {
        self.effective.saturating_sub(self.used())
    }
    pub fn refresh(&mut self, dit_used: usize) {
        // Leave 4 GiB for the VAE, transient layer buffers and other processes.
        let cap = available()
            .map(|free| {
                free.saturating_add(self.used() + dit_used)
                    .saturating_sub(4 * GIB)
            })
            .unwrap_or(self.limit);
        self.trim(cap.min(self.limit));
    }
    // Every streamed DiT block is needed on each remaining denoising step.
    // Give it priority over text projections (read once per *new* prompt).
    // Keep prompts, canvas latents and multimodal conditions intact.
    pub fn reserve_streamed(&mut self, count: usize, bytes: usize) {
        if count == 0 || bytes == 0 { return; }
        let evictable = self.spare() + self.text_bytes;
        let target = count.min(evictable / bytes) * bytes;
        while self.spare() < target {
            if !self.drop_projection() { break; }
        }
    }
    fn drop_projection(&mut self) -> bool {
        let Some(key) = self.weights.keys().max().copied() else { return false; };
        self.text_bytes -= self.weights.remove(&key).unwrap().len();
        true
    }
    fn trim(&mut self, limit: usize) {
        self.effective = limit;
        while self.used() > limit {
            if self.drop_projection() { continue; }
            if let Some((_, entry)) = self.edits.pop_front() {
                match entry {
                    Cached::Canvas(_) => self.canvas_bytes -= entry.bytes(),
                    Cached::Picture(_) => self.reference_bytes -= entry.bytes(),
                    Cached::Condition(_) => self.condition_bytes -= entry.bytes(),
                }
            } else {
                self.pop_oldest();
            }
        }
    }
    fn pop_oldest(&mut self) {
        if let Some((ids, v)) = self.prompts.pop_front() {
            self.prompt_bytes -= 4 * (ids.len() + v.len());
        }
    }
    pub fn prompt(&mut self, ids: &[u32]) -> Option<Arc<Vec<f32>>> {
        let index = self.prompts.iter().position(|(key, _)| key == ids)?;
        let entry = self.prompts.remove(index)?;
        let out = entry.1.clone();
        self.prompts.push_back(entry);
        self.prompt_hits += 1;
        Some(out)
    }
    pub fn remember(&mut self, ids: &[u32], v: &Arc<Vec<f32>>, dit_used: usize) {
        let bytes = 4 * (ids.len() + v.len());
        let cap = self.effective.saturating_sub(dit_used).min(64 * MIB);
        if bytes > cap {
            return;
        }
        while self.prompt_bytes + bytes > cap {
            self.pop_oldest();
        }
        let effective = self.effective;
        self.trim(effective - dit_used - bytes);
        self.effective = effective;
        self.prompts.push_back((ids.to_vec(), v.clone()));
        self.prompt_bytes += bytes;
    }
    fn lookup(&mut self, key: &Key) -> Option<&Cached> {
        let idx = self.edits.iter().position(|(k, _)| k == key)?;
        let item = self.edits.remove(idx)?;
        self.edits.push_back(item);
        self.edits.back().map(|v| &v.1)
    }
    pub fn picture(&mut self, key: &Key) -> Option<Arc<PictureFeatures>> {
        if let Some(Cached::Picture(v)) = self.lookup(key) {
            let hit = v.clone();
            self.reference_hits += 1;
            Some(hit)
        } else {
            self.reference_misses += 1;
            None
        }
    }
    pub fn condition(&mut self, key: &Key) -> Option<Arc<Vec<f32>>> {
        if let Some(Cached::Condition(v)) = self.lookup(key) {
            let hit = v.clone();
            self.condition_hits += 1;
            Some(hit)
        } else {
            self.condition_misses += 1;
            None
        }
    }
    fn retain_edit(&mut self, key: Key, entry: Cached, dit_used: usize) {
        let size = entry.bytes();
        let effective = self.effective;
        if size == 0
            || size > effective.saturating_sub(dit_used)
            || self.edits.iter().any(|(k, _)| k == &key)
        {
            return;
        }
        // Prefer high-cost edit features to copies of streaming projections.
        self.trim(effective - dit_used - size);
        self.effective = effective;
        match &entry {
            Cached::Canvas(_) => self.canvas_bytes += size,
            Cached::Picture(_) => self.reference_bytes += size,
            Cached::Condition(_) => self.condition_bytes += size,
        }
        self.edits.push_back((key, entry));
    }
    pub fn canvas(&mut self, key: &Key) -> Option<Arc<Vec<f32>>> {
        if let Some(Cached::Canvas(v)) = self.lookup(key) {
            let hit = v.clone();
            self.canvas_hits += 1;
            Some(hit)
        } else {
            None
        }
    }
    pub fn remember_canvas(&mut self, key: Key, data: Arc<Vec<f32>>, dit_used: usize) {
        self.retain_edit(key, Cached::Canvas(data), dit_used);
    }
    pub fn remember_picture(&mut self, key: Key, data: Arc<PictureFeatures>, dit_used: usize) {
        self.retain_edit(key, Cached::Picture(data), dit_used);
    }
    pub fn remember_condition(&mut self, key: Key, data: Arc<Vec<f32>>, dit_used: usize) {
        self.retain_edit(key, Cached::Condition(data), dit_used);
    }
    pub fn snapshot(&self) -> HashMap<(usize, usize), Projection> {
        self.weights.clone()
    }
    // Count where the producer actually got each projection. The main thread
    // can trim weights after snapshot() but before it receives the layer.
    pub fn admit_prefetched(&mut self, layer: usize, bufs: &[Projection], dit_used: usize, file_bytes: u64) {
        let total: u64 = bufs.iter().map(|b| b.len() as u64).sum();
        self.read_bytes += file_bytes;
        self.hits += total - file_bytes;
        self.admit(layer, bufs, dit_used);
    }
    fn admit(&mut self, layer: usize, bufs: &[Projection], dit_used: usize) {
        // The same sequential scan is repeated for every new prompt. A stable
        // set of projections avoids an LRU miss on every layer of every pass.
        for (i, data) in bufs.iter().enumerate() {
            if self.weights.contains_key(&(layer, i)) {
                continue;
            }
            let reserve = (self.effective / 16)
                .min(64 * MIB)
                .saturating_sub(self.prompt_bytes);
            if data.len() <= self.spare().saturating_sub(dit_used + reserve) {
                self.weights.insert((layer, i), data.clone());
                self.text_bytes += data.len();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reserve_whole_streaming_blocks_without_evicting_conditions() {
        let mut c = HostCache::new(1024);
        c.admit(0, &[Arc::new(vec![0; 400]), Arc::new(vec![0; 400])], 0);
        let a = Arc::new(vec![1.; 10]);
        c.remember(&[1], &a, 0);
        c.remember_canvas([4; 32], a.clone(), 0);
        c.reserve_streamed(0, 256);
        c.reserve_streamed(1, 1024);
        assert_eq!(c.text_bytes, 800);
        c.reserve_streamed(1, 256);
        assert_eq!(c.text_bytes, 400);
        assert!(c.spare() >= 256);
        c.reserve_streamed(50, 256);
        assert_eq!(c.text_bytes, 0);
        assert!(Arc::ptr_eq(&c.prompt(&[1]).unwrap(), &a));
        assert!(Arc::ptr_eq(&c.canvas(&[4; 32]).unwrap(), &a));
        assert_eq!(c.used(), 84);
        assert_eq!(c.effective, 1024);
    }

    #[test]
    fn prefetched_source_survives_a_budget_trim() {
        let mut c = HostCache::new(1024);
        c.admit_prefetched(1, &[Arc::new(vec![1; 400])], 0, 400);
        let cached = c.snapshot().remove(&(1, 0)).unwrap();
        c.trim(0);
        c.admit_prefetched(1, &[cached, Arc::new(vec![2; 20])], 0, 20);
        assert_eq!((c.read_bytes, c.hits, c.used()), (420, 400, 0));
    }

    #[test]
    fn budget_and_pressure() {
        assert_eq!(parse_limit("auto", 12 * GIB).unwrap(), 4 * GIB);
        assert_eq!(parse_limit("auto", GIB).unwrap(), 0);
        assert_eq!(parse_limit("3GB", 0).unwrap(), 3 * GIB);
        for s in ["bad", "4", "-2gb", "18446744073709551615gb"] {
            assert!(parse_limit(s, 0).is_err());
        }
        let mut c = HostCache::new(1024);
        let weights = [Arc::new(vec![1; 500]), Arc::new(vec![2; 500])];
        c.admit_prefetched(0, &weights, 200, 1000);
        assert_eq!(c.text_bytes, 500);
        c.admit_prefetched(0, &weights, 200, 500);
        assert_eq!(c.hits, 500);
        let a = Arc::new(vec![1.; 10]);
        c.remember(&[1], &a, 200);
        c.remember(&[2], &a, 200);
        assert!(Arc::ptr_eq(&c.prompt(&[1]).unwrap(), &a));
        assert!(c.used() + 200 <= c.limit);
        c.trim(44);
        assert!(c.prompt(&[2]).is_none());
        assert_eq!(c.used(), 44);
        c.trim(0);
        c.admit(0, &weights, 0);
        c.remember(&[1], &a, 0);
        assert_eq!(c.used(), 0);
    }
}

#[cfg(test)]
mod edit_tests {
    use super::*;
    #[test]
    fn edit_cache_respects_dit_bytes_evicts_oldest_and_releases() {
        let mut c = HostCache::new(256);
        let pic = Arc::new(PictureFeatures {
            grid: [1, 1],
            merged: Arc::new(vec![1.; 4]),
            deep: std::array::from_fn(|_| Arc::new(vec![1.; 4])),
            latent_shape: [2, 2],
            latent: vec![1.; 4],
        });
        let condition = Arc::new(vec![4.; 20]);
        c.admit(0, &[Arc::new(vec![1; 140])], 80);
        c.remember_picture([1; 32], pic.clone(), 80);
        c.remember_condition([2; 32], condition.clone(), 80);
        assert_eq!(
            (c.used(), c.text_bytes, c.reference_bytes, c.condition_bytes),
            (160, 0, 80, 80)
        );
        assert!(Arc::ptr_eq(&condition, &c.condition(&[2; 32]).unwrap()));
        assert!(Arc::ptr_eq(&pic, &c.picture(&[1; 32]).unwrap()));
        c.remember_condition([3; 32], condition, 80);
        assert_eq!(c.used(), 160);
        assert!(c.condition(&[2; 32]).is_none());
        assert!(c.picture(&[1; 32]).is_some());
        c.clear();
        assert_eq!((c.used(), c.reference_hits, c.condition_hits), (0, 0, 0));
        c.trim(0);
        c.remember_picture([1; 32], pic, 0);
        assert_eq!(c.used(), 0);
    }
}
