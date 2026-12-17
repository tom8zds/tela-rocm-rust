//! Tile only token-independent work. All keys and values are ready before
//! calling attention once over the complete (text, audio, video) sequence.
use super::*;
use crate::video_kitchen::Packing;
use std::ffi::c_void;

type Result<T> = std::result::Result<T, String>;

// One source of truth for allocation and the VRAM admission check. Leave
// room for the largest supported rank (64) and smallest INT4 group (64).
#[derive(Clone, Copy, Debug)]
pub(crate) struct VideoPlan {
    pub rows: usize,
    pub tile: usize,
    pub q: usize,
    pub shared: usize,
    pub reuse_v: bool,
    pub ck_packing: Packing,
}
impl VideoPlan {
    pub fn new(rows: usize, chunk: usize) -> Result<Self> {
        if !(1..=65535).contains(&rows) || chunk > 65536 || chunk % 64 != 0 {
            return Err(
                "video needs 1..65535 rows and a chunk of 0 or a multiple of 64 up to 65536".into(),
            );
        }
        let rows = rows.next_multiple_of(64);
        let tile = if chunk == 0 { rows } else { rows.min(chunk) };
        // The dead projected QKV buffer also covers packed INT8 attention,
        // BF16 transposed V and the FP32 stream projection outside the block.
        let shared = (tile * 2 * FFN * BF16).max(crate::attn_int8::workspace_bytes(rows, HEADS)?);
        let q = rows * INNER * BF16;
        Ok(Self {
            rows,
            tile,
            q: q.max(tile * FFN * BF16),
            shared,
            reuse_v: false,
            ck_packing: Packing::Separate,
        })
    }
    // Never infer packing from the buffer size: FC1 can dominate all
    // three layouts. Keep the chosen layout with the admitted capacity.
    pub fn with_workspace(mut self, workspace: usize, packing: Packing) -> Self {
        if packing.compact() {
            self.shared = self.tile * 2 * FFN * BF16;
        }
        self.shared = self.shared.max(workspace);
        self.ck_packing = packing;
        self
    }
    // INT8 packs V and BF16 WMMA transposes V on the same stream before
    // any output is written. Scalar BF16 reads V throughout attention.
    pub fn reuse_packed_v(mut self) -> Self {
        self.reuse_v = self.tile < self.rows;
        self
    }
    pub fn bytes(self) -> usize {
        self.rows * (if self.reuse_v { 2 } else { 3 }) * INNER * BF16
            + self.q
            + self.shared
            + self.tile * (HIDDEN * BF16 + MAX_K + (MAX_K / 64 + 64 + 1) * F32)
    }
}

impl DevBlockScratch {
    // Switch only between kernels that consume the same BTHD operands. The
    // dense kernel needs Kv (never the SOL-only KvLive scratch aliases).
    pub(crate) fn select_video_attention(
        &mut self,
        mode: Attention,
        planned: Packing,
    ) -> Result<()> {
        let kernel = crate::video_kitchen::Kernel::for_attention(mode)
            .ok_or("expected a CK video attention kernel")?;
        let packing = planned.effective(Some(kernel));
        if self.image.is_some() || kernel.plan(self.rows, HEADS, packing)?.0 > self.qkv.bytes {
            return Err("short video attention workspace".into());
        }
        self.ck_packing = packing;
        self.kernels.attention = mode;
        Ok(())
    }
}

#[cfg(test)]
impl DevBlockScratch {
    // Sum the requested sizes of the owned HIP buffers allocated by
    // with_plan. Per-block modulation, allocator overhead and weights are
    // outside both this measurement and VideoPlan::bytes().
    pub(crate) fn video_allocations(&self) -> (usize, usize) {
        assert!(self.image.is_none() && self.acc.is_some());
        let bytes = [
            &self.normed,
            &self.qkv,
            &self.q,
            &self.k,
            &self.v,
            &self.q_i8,
            &self.xr,
            &self.sx,
        ]
        .into_iter()
        .chain(&self.attn)
        .chain(&self.acc)
        .map(|b| b.bytes)
        .sum();
        (bytes, self.qkv.bytes)
    }
}

fn check(rc: i32) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(crate::hip_error(rc))
    }
}

extern "C" {
    fn tela_video_modulation(
        video: *const f32,
        audio: *const f32,
        reference: *const f32,
        weight: *const c_void,
        bias: *const c_void,
        sh1: *mut c_void,
        sc1: *mut c_void,
        gate1: *mut c_void,
        sh2: *mut c_void,
        sc2: *mut c_void,
        gate2: *mut c_void,
    ) -> i32;
}
impl BlockModulation {
    pub(crate) fn video() -> Result<Self> {
        let buf = || DeviceBuffer::new(4 * HIDDEN * F32);
        Ok(Self {
            staging: Vec::new(),
            shift1: buf()?,
            scale1: buf()?,
            gate1: buf()?,
            shift2: buf()?,
            scale2: buf()?,
            gate2: buf()?,
        })
    }
    pub(crate) fn project_video(
        &mut self,
        video: &[f32; 8],
        audio: &[f32; 8],
        reference: Option<&[f32; 8]>,
        weight: &DeviceBuffer,
        bias: &DeviceBuffer,
    ) -> Result<()> {
        let bytes = 3 * 6 * HIDDEN * F32;
        if weight.bytes != 8 * bytes || bias.bytes != bytes || self.shift1.bytes != 4 * HIDDEN * F32
        {
            return Err("invalid video modulation shape".into());
        }
        check(unsafe {
            tela_video_modulation(
                video.as_ptr(),
                audio.as_ptr(),
                reference.map_or(std::ptr::null(), |v| v.as_ptr()),
                weight.ptr,
                bias.ptr,
                self.shift1.ptr,
                self.scale1.ptr,
                self.gate1.ptr,
                self.shift2.ptr,
                self.scale2.ptr,
                self.gate2.ptr,
            )
        })
    }
    #[cfg(test)]
    pub(crate) fn assert_same_video(&self, other: &Self) -> Result<()> {
        let mut a = vec![0u32; other.shift1.bytes / F32];
        let mut b = vec![0u32; a.len()];
        let left = [
            &self.shift1,
            &self.scale1,
            &self.gate1,
            &self.shift2,
            &self.scale2,
            &self.gate2,
        ];
        let right = [
            &other.shift1,
            &other.scale1,
            &other.gate1,
            &other.shift2,
            &other.scale2,
            &other.gate2,
        ];
        for (part, (x, y)) in left.into_iter().zip(right).enumerate() {
            x.download(&mut a)?;
            y.download(&mut b)?;
            if let Some(i) = a.iter().zip(&b).position(|(x, y)| x != y) {
                return Err(format!("video modulation part {part} offset {i} differs"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_video_capacity_and_tail_rows() {
        for rows in [
            1, 63, 64, 65, 127, 128, 129, 2048, 4095, 4096, 4097, 11178, 35313, 35337, 45000, 65535,
        ] {
            let full = VideoPlan::new(rows, 0).unwrap();
            assert_eq!(full.bytes(), DevBlockScratch::video_bytes_for_rows(rows));
            for chunk in [64, 2048, 4096, 8192, 65536] {
                let plan = VideoPlan::new(rows, chunk).unwrap();
                assert!(plan.shared >= rows * HIDDEN * 4);
                assert!(plan.shared >= crate::attn_int8::workspace_bytes(rows, HEADS).unwrap());
                assert!(plan.shared >= plan.tile * 2 * FFN * BF16);
                assert!(plan.q >= plan.tile * FFN * BF16 && plan.q >= rows * INNER * BF16);
                assert!(plan.bytes() <= full.bytes());
                let packed = plan.reuse_packed_v();
                assert!(packed.shared >= rows.next_multiple_of(32) * INNER * BF16);
                if rows == 35337 && chunk == 4096 {
                    assert_eq!(plan.bytes() - packed.bytes(), 507379712);
                }
                assert_eq!(
                    plan.bytes() - packed.bytes(),
                    if rows > chunk {
                        plan.rows * INNER * BF16
                    } else {
                        0
                    }
                );
            }
        }
        for (rows, chunk) in [(0, 64), (65536, 64), (128, 1), (128, 65), (128, 65537)] {
            assert!(VideoPlan::new(rows, chunk).is_err());
        }
    }
}
