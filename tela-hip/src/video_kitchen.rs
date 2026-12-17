//! Native Comfy Kitchen HIP, specialized to unmasked H3 video BTHD tensors.
//! The DiT uses BF16. The decoder keeps post-RoPE Q/K in FP32 and V in FP16.
//! Input quantization and packing are part of the timed GPU operation.
use crate::{
    dev_block::{Attention, HEADS, HEAD_DIM},
    DeviceBuffer,
};
use std::ffi::c_void;
#[cfg(test)]
mod dual;
#[cfg(test)]
pub(crate) mod heads;
#[cfg(test)]
pub(crate) mod spatial;
#[cfg(test)]
pub(crate) mod staging;

type Result<T> = std::result::Result<T, String>;
extern "C" {
    fn tela_ck_workspace(
        mode: i32,
        rows: i32,
        heads: i32,
        counts: *mut usize,
        packed_v: *mut usize,
        reuse_q: i32,
    ) -> usize;
    fn tela_ck_video(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        workspace: *mut c_void,
        bytes: usize,
        mode: i32,
        rows: i32,
        heads: i32,
        scale: f32,
        tau: f32,
        sinks: i32,
        suffix: i32,
        external_v: *mut c_void,
        q_bytes: usize,
        query_order: *const i32,
        pilot_heads: i32,
        head_stats: *mut c_void,
        stats_bytes: usize,
        zero_heads: i32,
        samples: i32,
        reuse_k: i32,
    ) -> i32;
}
// D64 only. Keep this out of the D128 kernel enum to avoid accepting
// BF16 buffers where the decoder requires 32-bit Q/K values.
const VAE_MODE: i32 = 4;
const VAE_HEADS: usize = 32;
const VAE_DIM: usize = 64;
pub(crate) fn vae_bytes(rows: usize) -> Result<usize> {
    if !(1..=7 * 16 * 16 + 5).contains(&rows) {
        return Err("invalid H3 decoder sequence".into());
    }
    let size = unsafe {
        tela_ck_workspace(
            VAE_MODE,
            rows as i32,
            VAE_HEADS as i32,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
        )
    };
    if size == 0 {
        return Err("CK decoder attention requires gfx1100".into());
    }
    Ok(size)
}
pub(crate) fn vae_at(
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    out: &mut DeviceBuffer,
    work: &mut DeviceBuffer,
    rows: usize,
    tile: usize,
) -> Result<()> {
    let needed = vae_bytes(rows)?;
    let n = rows * VAE_HEADS * VAE_DIM;
    if tile >= 4
        || q.bytes < n * 4
        || k.bytes < n * 4
        || v.bytes < n * 2
        || out.bytes < (tile + 1) * n * 2
        || work.bytes < needed
    {
        return Err("short CK decoder tensor or workspace".into());
    }
    let rc = unsafe {
        tela_ck_video(
            q.ptr,
            k.ptr,
            v.ptr,
            out.ptr.byte_add(tile * n * 2),
            work.ptr,
            work.bytes,
            VAE_MODE,
            rows as i32,
            VAE_HEADS as i32,
            0.125,
            1.,
            0,
            0,
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
            0,
            -1,
            0,
            0,
        )
    };
    if rc != 0 {
        return Err(format!("CK decoder attention: {}", crate::hip_error(rc)));
    }
    Ok(())
}

// Values match the tela_ck_workspace ABI. KvLive is specific to direct SOL.
#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Packing {
    #[default]
    Separate = 0,
    V = 1,
    Kv = 2,
    KvLive = 3,
}
impl From<bool> for Packing {
    fn from(compact: bool) -> Self {
        if compact {
            Self::V
        } else {
            Self::Separate
        }
    }
}
impl Packing {
    // Resolve once before sizing the workspace. Dense CK has no SOL
    // scratch to alias, but still uses both halves. Other modes keep Q.
    pub(crate) fn effective(self, kernel: Option<Kernel>) -> Self {
        match kernel {
            None => Self::Separate,
            Some(Kernel::Dense | Kernel::DenseTiled) if self == Self::KvLive => Self::Kv,
            Some(_) => self,
        }
    }
    pub(crate) fn compact(self) -> bool {
        self != Self::Separate
    }
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Separate => "separate",
            Self::V => "v",
            Self::Kv => "kv",
            Self::KvLive => "kv-live",
        }
    }
    fn q_bytes(self, rows: usize, heads: usize) -> usize {
        // KvLive has the same external operands as Kv, not a third half.
        (self as usize).min(2) * rows.next_multiple_of(64) * heads * HEAD_DIM
    }
    fn k_mode(self) -> i32 {
        match self {
            Self::Separate | Self::V => 0,
            Self::Kv => 1,
            Self::KvLive => 2,
        }
    }
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kernel {
    Dense = 1,
    Sol = 2,
    SolTiled = 3,
    DenseTiled = 5,
    #[cfg(test)]
    SolBatch = 6,
    #[cfg(test)]
    SolPrefetch = 7,
    #[cfg(test)]
    SolHeadOrder = 8,
    #[cfg(test)]
    SolGroupOrder = 9,
}
impl Kernel {
    pub(crate) fn for_attention(a: Attention) -> Option<Self> {
        match a {
            Attention::KitchenInt8 => Some(Self::Dense),
            Attention::KitchenInt8Tiled => Some(Self::DenseTiled),
            Attention::KitchenSol => Some(Self::Sol),
            Attention::KitchenSolTiled => Some(Self::SolTiled),
            _ => None,
        }
    }
    pub(crate) fn routed(self) -> bool {
        !matches!(self, Self::Dense | Self::DenseTiled)
    }
    pub(crate) fn plan(
        self,
        rows: usize,
        heads: usize,
        packing: impl Into<Packing>,
    ) -> Result<(usize, usize)> {
        if !(1..=65535).contains(&rows) || !(1..=HEADS).contains(&heads) {
            return Err("invalid Comfy Kitchen video dimensions".into());
        }
        let mut offset = 0;
        let bytes = unsafe {
            tela_ck_workspace(
                self as i32,
                rows as i32,
                heads as i32,
                &mut offset,
                std::ptr::null_mut(),
                packing.into() as i32,
            )
        };
        if bytes == 0
            || (self.routed() && (offset == 0 || offset + heads * rows.div_ceil(64) * 4 > bytes))
        {
            return Err(
                "invalid Comfy Kitchen workspace or unsupported build (requires gfx1100)".into(),
            );
        }
        Ok((bytes, offset))
    }
    #[cfg(test)]
    pub(crate) fn bytes(self, rows: usize) -> Result<usize> {
        Ok(self.plan(rows, HEADS, false)?.0)
    }
    #[cfg(test)]
    pub(crate) fn compact_bytes(self, rows: usize) -> Result<usize> {
        Ok(self.plan(rows, HEADS, true)?.0)
    }
}

/// Only complete target-video blocks can be approximated. Rounding outwards
/// keeps mixed audio/video and video/reference tiles exact in both directions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Region {
    pub start: usize,
    pub end: usize,
}
impl Region {
    fn bounds(self, rows: usize) -> Result<(usize, usize)> {
        if self.start >= self.end || self.end > rows {
            return Err("invalid SOL target-video range".into());
        }
        Ok((
            self.start.div_ceil(64),
            if self.end == rows {
                rows.div_ceil(64)
            } else {
                self.end / 64
            },
        ))
    }
}
// Only the production block can surrender Q. Standalone probes retain
// the same Q across all timed methods and must never overwrite it.
pub(crate) enum Query<'a> {
    Preserve(&'a DeviceBuffer),
    Consume(&'a mut DeviceBuffer),
    ConsumeBoth(&'a mut DeviceBuffer),
    ConsumeLive(&'a mut DeviceBuffer),
    #[cfg(test)]
    Spatial(&'a DeviceBuffer, &'a spatial::Spatial),
    #[cfg(test)]
    // None: promote to all keys. Some(z): first z use tau=0, rest tau=0.5.
    Pilot {
        q: &'a DeviceBuffer,
        budget: usize,
        zero: Option<usize>,
        samples: usize,
        stats: &'a mut DeviceBuffer,
    },
}
impl Query<'_> {
    pub(crate) fn packing(&self) -> Packing {
        match self {
            Self::Consume(_) => Packing::V,
            Self::ConsumeBoth(_) => Packing::Kv,
            Self::ConsumeLive(_) => Packing::KvLive,
            _ => Packing::Separate,
        }
    }
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    mode: Kernel,
    q: Query<'_>,
    k: &DeviceBuffer,
    v: &mut DeviceBuffer,
    out: Option<&mut DeviceBuffer>,
    work: &mut DeviceBuffer,
    rows: usize,
    heads: usize,
    region: Region,
) -> Result<()> {
    run_routed(mode, q, k, v, out, work, rows, heads, region, Some(1.))
}

// None is the SOL all-key diagnostic. Tau zero is still sparse for
// negative proxy scores, so all-key routing must explicitly pin all keys.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_routed(
    mode: Kernel,
    q: Query<'_>,
    k: &DeviceBuffer,
    v: &mut DeviceBuffer,
    out: Option<&mut DeviceBuffer>,
    work: &mut DeviceBuffer,
    rows: usize,
    heads: usize,
    region: Region,
    tau: Option<f32>,
) -> Result<()> {
    if tau.is_some_and(|t| !t.is_finite() || t < 0.) {
        return Err("invalid SOL threshold".into());
    }
    let packing = q.packing();
    let (needed, _) = mode.plan(rows, heads, packing)?;
    #[cfg(test)]
    let (budget, stats, stats_bytes, zero_heads, samples) = if let Query::Pilot {
        budget,
        zero,
        samples,
        stats: buf,
        ..
    } = &q
    {
        if mode != Kernel::SolTiled
            || tau.is_none()
            || zero.is_some_and(|z| z > *budget || tau != Some(1.))
            || !(1..=heads).contains(budget)
            || buf.bytes < heads * 8
        {
            return Err("invalid SOL pilot budget or buffer".into());
        }
        heads::blocks(rows, region)?;
        heads::slots(*samples)?;
        (
            *budget as i32,
            buf.ptr,
            buf.bytes,
            zero.map_or(-1, |z| z as i32),
            *samples as i32,
        )
    } else {
        (0, std::ptr::null_mut(), 0, -1, 0)
    };
    #[cfg(not(test))]
    let (budget, stats, stats_bytes, zero_heads, samples) = (0, std::ptr::null_mut(), 0, -1, 0);
    let (q, external_v, order): (&DeviceBuffer, *mut c_void, *const i32) = match q {
        Query::Preserve(q) => (q, std::ptr::null_mut(), std::ptr::null()),
        #[cfg(test)]
        Query::Spatial(q, map) => (q, std::ptr::null_mut(), map.ptr(rows, region, mode)?),
        #[cfg(test)]
        Query::Pilot { q, .. } => (q, std::ptr::null_mut(), std::ptr::null()),
        Query::Consume(q) | Query::ConsumeBoth(q) | Query::ConsumeLive(q) => {
            (q, q.ptr, std::ptr::null())
        }
    };
    if q.bytes < packing.q_bytes(rows, heads) {
        return Err("short Q allocation for packed video operands".into());
    }
    let size = rows * heads * HEAD_DIM * 2;
    let (dst, capacity) = out.map_or((v.ptr, v.bytes), |b| (b.ptr, b.bytes));
    if work.bytes < needed
        || [q.bytes, k.bytes, v.bytes, capacity]
            .iter()
            .any(|&n| n < size)
    {
        return Err("short Comfy Kitchen video buffer".into());
    }
    let (prefix, suffix) = if mode.routed() {
        let bounds = region.bounds(rows)?;
        if tau.is_none() {
            (rows.div_ceil(64), rows.div_ceil(64))
        } else {
            bounds
        }
    } else {
        (0, 0)
    };
    // The default stream finishes quantizing/transposing V before either
    // backend writes `dst`. No input is read from V by any later kernel.
    let rc = unsafe {
        tela_ck_video(
            q.ptr,
            k.ptr,
            v.ptr,
            dst,
            work.ptr,
            work.bytes,
            mode as i32,
            rows as i32,
            heads as i32,
            1. / (HEAD_DIM as f32).sqrt(),
            tau.unwrap_or(1.),
            prefix as i32,
            suffix as i32,
            external_v,
            if external_v.is_null() { 0 } else { q.bytes },
            order,
            budget,
            stats,
            stats_bytes,
            zero_heads,
            samples,
            packing.k_mode(),
        )
    };
    if rc != 0 {
        return Err(format!("Comfy Kitchen {mode:?}: {}", crate::hip_error(rc)));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn routed_fraction(
    work: &DeviceBuffer,
    rows: usize,
    heads: usize,
    region: Region,
    reuse_q: bool,
) -> Result<f64> {
    Ok(routed_counts(work, rows, heads, region, reuse_q)?.0)
}

#[cfg(test)]
pub(crate) fn routed_counts(
    work: &DeviceBuffer,
    rows: usize,
    heads: usize,
    region: Region,
    packing: impl Into<Packing>,
) -> Result<(f64, Vec<i32>)> {
    let (_, offset) = Kernel::Sol.plan(rows, heads, packing)?;
    let groups = rows.div_ceil(64);
    let (prefix, suffix) = region.bounds(rows)?;
    let mut counts = vec![0i32; heads * groups];
    work.download_at(offset, &mut counts)?;
    let mut sum = 0usize;
    for (i, &n) in counts.iter().enumerate() {
        let block = i % groups;
        let protected = block < prefix || block >= suffix;
        if !(1..=groups as i32).contains(&n)
            || (protected && n != groups as i32)
            || (n as usize) < groups - suffix.saturating_sub(prefix)
        {
            return Err(format!("invalid SOL route count {n} at {i}"));
        }
        sum += n as usize;
    }
    Ok((sum as f64 / (heads * groups * groups) as f64, counts))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn text_audio_and_reference_blocks_are_protected() -> Result<()> {
        assert_eq!(
            Region {
                start: 446,
                end: 35337
            }
            .bounds(35337)?,
            (7, 553)
        );
        assert_eq!(
            Region {
                start: 446,
                end: 35337
            }
            .bounds(35337 + 943)?,
            (7, 552)
        );
        assert_eq!(
            Region {
                start: 448,
                end: 512
            }
            .bounds(1024)?,
            (7, 8)
        );
        assert!(Region {
            start: 0,
            end: 1025
        }
        .bounds(1024)
        .is_err());
        assert!(Region::default().bounds(1024).is_err());
        Ok(())
    }
    #[test]
    fn decoder_workspace_fits_idle_projection_source() -> Result<()> {
        if env!("TELA_COMPILED_ARCH") != "gfx1100" {
            return Ok(());
        }
        for cells in 1..=256 {
            let m = 7 * cells + 5;
            let size = vae_bytes(m)?;
            assert!(size >= m * VAE_HEADS * VAE_DIM * 3);
            assert!(size <= m * 8192 * 4);
        }
        assert!(vae_bytes(0).is_err() && vae_bytes(1798).is_err());
        Ok(())
    }

    #[test]
    fn workspace_uses_the_compiled_plan() -> Result<()> {
        if env!("TELA_COMPILED_ARCH") != "gfx1100" {
            return Ok(());
        }
        for mode in [
            Kernel::Dense,
            Kernel::DenseTiled,
            Kernel::Sol,
            Kernel::SolTiled,
        ] {
            let mut last = 0;
            for rows in [1, 16, 63, 64, 65, 127, 128, 129, 2048, 2049, 35337, 65535] {
                let bytes = mode.bytes(rows)?;
                if mode == Kernel::DenseTiled {
                    assert_eq!(bytes, Kernel::Dense.bytes(rows)?);
                    if rows == 35337 {
                        assert_eq!(bytes, 768_747_616);
                    }
                }
                assert!(bytes >= last && bytes >= 3 * rows * HEADS * HEAD_DIM);
                last = bytes;
            }
            assert!(mode.bytes(0).is_err());
            assert!(mode.bytes(65536).is_err());
        }
        Ok(())
    }

    #[test]
    fn compact_workspace_covers_shorter_cfg_branches() -> Result<()> {
        if env!("TELA_COMPILED_ARCH") != "gfx1100" {
            return Ok(());
        }
        for mode in [
            Kernel::Dense,
            Kernel::DenseTiled,
            Kernel::Sol,
            Kernel::SolTiled,
        ] {
            let mut previous = 0;
            for rows in 1..=65535usize {
                let padded = rows.next_multiple_of(64);
                let packed = padded * HEADS * HEAD_DIM;
                let (bytes, cnt) = mode.plan(rows, HEADS, false)?;
                let (small, off) = mode.plan(rows, HEADS, true)?;
                assert_eq!(small + packed, bytes);
                assert_eq!(off + if mode.routed() { packed } else { 0 }, cnt);
                assert!(small >= previous && small >= 2 * rows * HEADS * HEAD_DIM);
                previous = small;
            }
        }
        Ok(())
    }

    // Inspect the actual bytes emitted by HIP, including every padded key.
    // The layout changes only the order of 64-byte runs in each head.
    fn packed_v(mode: Kernel, work: &DeviceBuffer, rows: usize, heads: usize) -> Result<Vec<u8>> {
        let mut off = 0;
        let size = unsafe {
            tela_ck_workspace(
                mode as i32,
                rows as i32,
                heads as i32,
                std::ptr::null_mut(),
                &mut off,
                0,
            )
        };
        let len = rows.next_multiple_of(64) * heads * HEAD_DIM;
        if off == 0 || off.checked_add(len).is_none_or(|end| end > size) || size > work.bytes {
            return Err("invalid packed V plan".into());
        }
        let mut values = vec![0u8; len];
        work.download_at(off, &mut values)?;
        Ok(values)
    }
    fn verify_v(base: &[u8], tiled: &[u8], rows: usize, heads: usize) -> Result<()> {
        let padded = rows.next_multiple_of(64);
        let slab = padded * HEAD_DIM;
        if base.len() != slab * heads || tiled.len() != base.len() {
            return Err("invalid V extent".into());
        }
        for h in 0..heads {
            for c in 0..HEAD_DIM {
                let src = h * slab + c * padded;
                if base[src + rows..src + padded].iter().any(|&v| v != 0) {
                    return Err(format!("nonzero V padding in head {h} channel {c}"));
                }
                for t in (0..padded).step_by(64) {
                    let dst = h * slab + t * HEAD_DIM + c * 64;
                    if base[src + t..src + t + 64] != tiled[dst..dst + 64] {
                        return Err(format!(
                            "packed V mismatch in head {h} channel {c} at key {t}"
                        ));
                    }
                }
            }
        }
        Ok(())
    }
    #[test]
    fn packed_v_rejects_wrong_stride_and_dirty_padding() -> Result<()> {
        let mut base = vec![0u8; 128 * HEAD_DIM * 2];
        let mut tiled = base.clone();
        let last = 128 * HEAD_DIM + 17 * 128 + 64;
        let packed = 128 * HEAD_DIM + 64 * HEAD_DIM + 17 * 64;
        base[last] = 13;
        tiled[packed] = 13;
        verify_v(&base, &tiled, 65, 2)?;
        assert!(verify_v(&base, &base, 65, 2).is_err());
        base[last + 1] = 1;
        tiled[packed + 1] = 1;
        assert!(verify_v(&base, &tiled, 65, 2).is_err());
        Ok(())
    }

    #[test]
    fn tiled_v_addresses_cover_all_fragments() {
        // Each transpose workgroup emits 4-byte channel runs. The exact
        // kernel consumes these runs through aligned 16-byte loads.
        for rows in [1usize, 63, 64, 65, 2049, 35337, 65535] {
            let padded = rows.next_multiple_of(64);
            let mut bytes = vec![0u32; padded * HEAD_DIM / 4];
            for first in (0..padded).step_by(64) {
                for idx in 0..512 {
                    let (cg, tg) = (idx / 16, (idx % 16) * 4);
                    for i in 0..4 {
                        let channel = 4 * cg + i;
                        let off = first * HEAD_DIM + channel * 64 + tg;
                        let sample = (channel * padded + first + tg + 1) as u32;
                        assert_eq!(std::mem::replace(&mut bytes[off / 4], sample), 0);
                    }
                }
            }
            for block in 0..padded / 64 {
                for i in 0..512 {
                    let (channel, part) = (i / 4, (i % 4) * 16);
                    for j in 0..4 {
                        let expected = channel * padded + block * 64 + part + j * 4 + 1;
                        assert_eq!(bytes[block * 2048 + i * 4 + j] as usize, expected);
                    }
                }
            }
        }
    }

    // A zero query produces a uniform distribution. Distinct head/channel
    // constants expose BTHD/BHTD mixups and a padded key in the denominator.
    #[test]
    #[ignore = "requires idle gfx1100, no model files"]
    fn kitchen_guarded_tails() -> Result<()> {
        crate::select_device(0)?;
        let heads = 3;
        for rows in [
            1usize, 15, 16, 17, 63, 64, 65, 127, 128, 129, 256, 257, 2047, 2048, 2049, 4097, 35337,
        ] {
            let n = rows * heads * HEAD_DIM;
            let mut seed = 0x63d12345u32;
            let mut sample = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (tela_core::to_bf16(((seed >> 16) as f32 - 32768.) / 16384.).to_bits() >> 16) as u16
            };
            let guard = 0x7fc1u16;
            let region = Region {
                start: if rows > 257 { 65 } else { 0 },
                end: if rows > 257 { rows - 17 } else { rows },
            };
            for random in [false, true] {
                let q = DeviceBuffer::upload(
                    &(0..n)
                        .map(|_| if random { sample() } else { 0 })
                        .collect::<Vec<u16>>(),
                )?;
                let k = DeviceBuffer::upload(&(0..n).map(|_| sample()).collect::<Vec<_>>())?;
                let mut values = (0..n)
                    .map(|i| {
                        if random {
                            sample()
                        } else {
                            0x3f00 + (i % (heads * HEAD_DIM)) as u16
                        }
                    })
                    .collect::<Vec<_>>();
                values.resize(n + 128, guard);
                let mut baseline = None;
                let mut original_v = Vec::new();
                for mode in [
                    Kernel::Dense,
                    Kernel::DenseTiled,
                    Kernel::Sol,
                    Kernel::SolTiled,
                ] {
                    let bytes = mode.plan(rows, heads, false)?.0;
                    let mut work = DeviceBuffer::new(bytes + 256)?;
                    work.write_at(bytes, &[0x5a; 256])?;
                    let mut v = DeviceBuffer::upload(&values)?;
                    let mut out = DeviceBuffer::upload(&vec![guard; n + 128])?;
                    run(
                        mode,
                        Query::Preserve(&q),
                        &k,
                        &mut v,
                        Some(&mut out),
                        &mut work,
                        rows,
                        heads,
                        region,
                    )?;
                    let mut result = vec![0u16; n + 128];
                    out.download(&mut result)?;
                    if mode.routed() {
                        routed_fraction(&work, rows, heads, region, false)?;
                    }
                    let packed = packed_v(mode, &work, rows, heads)?;
                    // Q may be shorter than padded V for rows < 32. Production
                    // allocates full padded Q. Check both live ends separately.
                    let qbytes = (n * 2).max(packed.len());
                    let mut temp_q = DeviceBuffer::new(qbytes + 256)?;
                    temp_q.write_at(qbytes, &[0x6d; 256])?;
                    let small = mode.plan(rows, heads, true)?.0;
                    let mut compact = DeviceBuffer::new(small + 256)?;
                    let mut v_out = DeviceBuffer::upload(&values)?;
                    for inplace in [false, true] {
                        crate::device_copy(&q, &mut temp_q, n)?;
                        compact.write_at(small, &[0x3a; 256])?;
                        if !inplace {
                            out.write_slice(0, &vec![guard; n + 128])?;
                        }
                        run(
                            mode,
                            Query::Consume(&mut temp_q),
                            &k,
                            &mut v_out,
                            if inplace { None } else { Some(&mut out) },
                            &mut compact,
                            rows,
                            heads,
                            region,
                        )?;
                        let mut got = vec![0u16; n + 128];
                        if inplace {
                            v_out.download(&mut got)?;
                        } else {
                            out.download(&mut got)?;
                        }
                        if got != result {
                            return Err(format!(
                                "compact {mode:?} output mismatch rows={rows} inplace={inplace}"
                            ));
                        }
                        let mut vt = vec![0u8; packed.len()];
                        temp_q.download(&mut vt)?;
                        if vt != packed {
                            return Err(format!("compact {mode:?} packed V mismatch rows={rows}"));
                        }
                        let mut tail = [0u8; 256];
                        temp_q.download_at(qbytes, &mut tail)?;
                        assert_eq!(tail, [0x6d; 256]);
                        compact.download_at(small, &mut tail)?;
                        assert_eq!(tail, [0x3a; 256]);
                        if mode.routed() {
                            assert_eq!(
                                routed_fraction(&work, rows, heads, region, false)?,
                                routed_fraction(&compact, rows, heads, region, true)?
                            );
                        }
                    }
                    match mode {
                        Kernel::Dense | Kernel::Sol => original_v = packed,
                        Kernel::DenseTiled
                        | Kernel::SolTiled
                        | Kernel::SolBatch
                        | Kernel::SolPrefetch
                        | Kernel::SolHeadOrder
                        | Kernel::SolGroupOrder => verify_v(&original_v, &packed, rows, heads)?,
                    }
                    run(
                        mode,
                        Query::Preserve(&q),
                        &k,
                        &mut v,
                        None,
                        &mut work,
                        rows,
                        heads,
                        region,
                    )?;
                    let mut inplace = vec![0u16; n + 128];
                    v.download(&mut inplace)?;
                    let mut tail = [0u8; 256];
                    work.download_at(bytes, &mut tail)?;
                    if tail != [0x5a; 256] || result[n..].iter().any(|&x| x != guard) {
                        return Err(format!("{mode:?} guard rows={rows}"));
                    }
                    for i in 0..n + 128 {
                        if result[i] != inplace[i]
                            || (i < n
                                && (result[i] & 0x7f80 == 0x7f80
                                    || (!random && result[i].abs_diff(values[i]) > 2)))
                        {
                            return Err(format!("{mode:?} rows={rows} random={random} at {i} result={:04x} in_place={:04x} input={:04x}",result[i],inplace[i],values[i]));
                        }
                    }
                    match mode {
                        Kernel::Dense | Kernel::Sol => baseline = Some(result),
                        Kernel::DenseTiled
                        | Kernel::SolTiled
                        | Kernel::SolBatch
                        | Kernel::SolPrefetch
                        | Kernel::SolHeadOrder
                        | Kernel::SolGroupOrder => {
                            if let Some(i) = baseline
                                .as_ref()
                                .unwrap()
                                .iter()
                                .zip(&result)
                                .position(|(a, b)| a != b)
                            {
                                return Err(format!(
                                    "{mode:?} layout mismatch rows={rows} random={random} at {i}"
                                ));
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
