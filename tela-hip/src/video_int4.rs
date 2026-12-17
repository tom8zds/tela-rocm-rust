//! Grouped signed INT4 video projections. The image codebook is unrelated.
use crate::{hip_error, DeviceBuffer};
use std::ffi::c_void;
use tela_core::{video::Projection, MappedSafeTensors};

type In = *const c_void;
type Out = *mut c_void;
extern "C" {
    fn tela_video_pack_panels(src: In, dst: Out, n: i32, k: i32) -> i32;
    fn tela_video_pack_scales(sw: Out, n: i32, groups: i32) -> i32;
    fn tela_video_smooth_down(down: Out, smooth: In, k: i32, rank: i32) -> i32;
    fn tela_video_int4(
        x: In,
        w: In,
        sw: In,
        smooth: In,
        down: In,
        up: In,
        q: Out,
        sx: Out,
        tmp: Out,
        y: Out,
        m: i32,
        n: i32,
        k: i32,
        group: i32,
        rank: i32,
        kernel: i32,
        folded: i32,
        packed_scales: i32,
        events: *const Out,
    ) -> i32;
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum Kernel {
    #[default]
    Wmma = 0,
    #[cfg(test)]
    Oracle = 1,
    Scalar = 2,
    Pipeline = 3,
    Wide = 4,
    Vector = 5,
    Rank4x4 = 6,
    Panels = 7,
    #[cfg(test)]
    PanelsQ = 8,
    PanelsQS = 9,
}
impl Kernel {
    pub(crate) fn activation_panels(self) -> bool {
        #[cfg(test)]
        if self == Self::PanelsQ {
            return true;
        }
        self == Self::PanelsQS
    }
    pub(crate) fn packed_weights(self) -> bool {
        self == Self::Panels || self.activation_panels()
    }
}
#[repr(i32)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum ScaleLayout {
    Original = 0,
    Packed = 1,
    Compact = 2,
}
pub struct VideoLinear {
    pub(crate) branch: Option<crate::video_lora::Branch>,
    kernel: Kernel,
    folded: bool,
    scales_layout: ScaleLayout,
    n: usize,
    k: usize,
    group: usize,
    rank: usize,
    codes: DeviceBuffer,
    scales: DeviceBuffer,
    smooth: DeviceBuffer,
    down: DeviceBuffer,
    up: DeviceBuffer,
}
impl VideoLinear {
    // Source can be the larger shared QKV workspace. The resident buffer
    // always has the original payload size, even on a partial final N tile.
    fn pack_codes(src: &DeviceBuffer, n: usize, k: usize) -> Result<DeviceBuffer, String> {
        if !(1..=28672).contains(&n)
            || !(64..=14336).contains(&k)
            || k % 64 != 0
            || src.bytes < n * k / 2
        {
            return Err("invalid video panel dimensions".into());
        }
        let mut dst = DeviceBuffer::new(n * k / 2)?;
        Self::pack_into(src, &mut dst, n, k)?;
        Ok(dst)
    }
    fn pack_into(
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        if !(1..=28672).contains(&n)
            || !(64..=14336).contains(&k)
            || k % 64 != 0
            || src.bytes < n * k / 2
            || dst.bytes < n * k / 2
        {
            return Err("invalid video panel buffer".into());
        }
        let rc = unsafe { tela_video_pack_panels(src.ptr, dst.ptr, n as i32, k as i32) };
        if rc != 0 {
            return Err(hip_error(rc));
        }
        Ok(())
    }
    pub fn upload(st: &MappedSafeTensors, p: &Projection) -> Result<Self, String> {
        Self::upload_with(
            st,
            p,
            crate::video_execution::VideoExecution::from_env()?.kernel,
        )
    }
    pub(crate) fn upload_with(
        st: &MappedSafeTensors,
        p: &Projection,
        kernel: Kernel,
    ) -> Result<Self, String> {
        Self::upload_staged(st, p, kernel, None, None)
    }
    pub(crate) fn upload_staged(
        st: &MappedSafeTensors,
        p: &Projection,
        kernel: Kernel,
        staged: Option<&crate::video_preload::Staged<'_>>,
        scratch: Option<&mut DeviceBuffer>,
    ) -> Result<Self, String> {
        // Recheck at the upload boundary even for a descriptor built from a different file.
        if p.n == 0 || p.k == 0 || p.n > 28672 || p.k > 14336 {
            return Err("invalid video projection shape".into());
        }
        let p = Projection::inspect(st, p.prefix.clone(), p.n, p.k)?;
        let load = |suffix: &str| {
            let name = format!("{}.{suffix}", p.prefix);
            if let Some(slot) = staged {
                DeviceBuffer::upload_direct(slot.get(&name)?)
            } else {
                DeviceBuffer::upload(st.bytes(&name).map_err(|e| e.to_string())?)
            }
        };
        if kernel.activation_panels() && p.group != 256 {
            return Err("video activation panels require groups of 256".into());
        }
        let codes = match (kernel.packed_weights(), scratch) {
            (true, Some(src)) => {
                let name = format!("{}.q_weight", p.prefix);
                if let Some(slot) = staged {
                    src.write_direct(slot.get(&name)?)?;
                } else {
                    src.write_at(0, st.bytes(&name).map_err(|e| e.to_string())?)?;
                }
                Self::pack_codes(src, p.n, p.k)?
            }
            (true, None) => Self::pack_codes(&load("q_weight")?, p.n, p.k)?,
            _ => load("q_weight")?,
        };
        Ok(Self {
            branch: None,
            folded: false,
            scales_layout: ScaleLayout::Original,
            kernel,
            n: p.n,
            k: p.k,
            group: p.group,
            rank: p.rank,
            codes,
            scales: load("w_scale")?,
            smooth: load("smooth_scale")?,
            down: load("lora_down")?,
            up: load("lora_up")?,
        })
    }
    // Only an exact shape match can reuse a streamed projection. Always
    // start from checkpoint bytes: smoothing and scale packing are in-place.
    pub(crate) fn refill_fast(
        &mut self,
        st: &MappedSafeTensors,
        p: &Projection,
        scratch: &mut DeviceBuffer,
    ) -> Result<(), String> {
        let p = Projection::inspect(st, p.prefix.clone(), p.n, p.k)?;
        if self.kernel != Kernel::PanelsQS
            || !self.folded
            || self.scales_layout != ScaleLayout::Compact
            || (p.n, p.k, p.group, p.rank) != (self.n, self.k, self.group, self.rank)
        {
            return Err("incompatible streamed video projection".into());
        }
        let read = |suffix: &str| {
            st.bytes(&format!("{}.{suffix}", p.prefix))
                .map_err(|e| e.to_string())
        };
        scratch.write_at(0, read("q_weight")?)?;
        Self::pack_into(scratch, &mut self.codes, p.n, p.k)?;
        for (name, dst) in [
            ("w_scale", &self.scales),
            ("smooth_scale", &self.smooth),
            ("lora_down", &self.down),
            ("lora_up", &self.up),
        ] {
            let src = read(name)?;
            if src.len() != dst.bytes {
                return Err("short streamed projection tensor".into());
            }
            dst.write_at(0, src)?;
        }
        self.folded = false;
        self.scales_layout = ScaleLayout::Original;
        self.smooth_down()?;
        self.pack_scales(true)
    }
    /// Resolve the checkpoint's rank compensation once per upload, not
    /// once per projection tile. The original smooth vector remains live
    /// for activation quantization. This does not touch the external LoRA.
    pub(crate) fn smooth_down(&mut self) -> Result<(), String> {
        if self.folded
            || !matches!(
                self.kernel,
                Kernel::Rank4x4 | Kernel::Panels | Kernel::PanelsQS
            )
            || self.down.bytes != 2 * self.k * self.rank
            || self.smooth.bytes != 2 * self.k
        {
            return Err("invalid pre-smoothed video weights".into());
        }
        let rc = unsafe {
            tela_video_smooth_down(
                self.down.ptr,
                self.smooth.ptr,
                self.k as i32,
                self.rank as i32,
            )
        };
        if rc != 0 {
            return Err(hip_error(rc));
        }
        self.folded = true;
        Ok(())
    }
    /// Match the 16-lane, four-column addressing of the fast projection.
    /// Runs once after upload, before any block uses these private scales.
    pub(crate) fn pack_scales(&mut self, compact: bool) -> Result<(), String> {
        if self.scales_layout != ScaleLayout::Original
            || !self.folded
            || self.kernel != Kernel::PanelsQS
            || self.group != 256
            || self.n % 128 != 0
            || self.k % 256 != 0
            || self.scales.bytes != self.n * (self.k / 256) * 2
        {
            return Err("invalid video scale packing".into());
        }
        let rc = unsafe {
            tela_video_pack_scales(self.scales.ptr, self.n as i32, (self.k / 256) as i32)
        };
        if rc != 0 {
            return Err(hip_error(rc));
        }
        self.scales_layout = if compact {
            ScaleLayout::Compact
        } else {
            ScaleLayout::Packed
        };
        Ok(())
    }
    #[cfg(test)]
    pub(crate) fn compact_probe(&mut self, compact: bool) {
        assert!(self.scales_layout != ScaleLayout::Original);
        self.scales_layout = if compact {
            ScaleLayout::Compact
        } else {
            ScaleLayout::Packed
        };
    }
    pub fn device_bytes(&self) -> usize {
        self.codes.bytes
            + self.scales.bytes
            + self.smooth.bytes
            + self.down.bytes
            + self.up.bytes
            + self.branch.as_ref().map_or(0, |b| b.bytes())
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn project_rows(
        &self,
        x: &DeviceBuffer,
        start: usize,
        y: &mut DeviceBuffer,
        m: usize,
        q: &DeviceBuffer,
        sx: &DeviceBuffer,
        tmp: &DeviceBuffer,
    ) -> Result<usize, String> {
        use crate::video_timing::{Interval, Phase};
        let base = Interval::begin(Phase::Base);
        self.launch(x, start, y, m, self.n, q, sx, tmp, self.kernel, None)?;
        drop(base);
        // Quantized activations are dead after the base projection. The
        // BF16 branch reads the original input at the same row offset.
        if let Some(branch) = &self.branch {
            let _timer = Interval::begin(Phase::Adapter);
            branch.apply(x, start, y, m, q, false)?;
        }
        Ok(self.n)
    }
    /// Input and output are BF16 [rows, channels]. No host-side model arithmetic.
    pub fn forward(&self, x: &DeviceBuffer, rows: usize) -> Result<DeviceBuffer, String> {
        self.run(x, rows, self.n, self.kernel)
    }
    fn run(
        &self,
        x: &DeviceBuffer,
        m: usize,
        n: usize,
        kernel: Kernel,
    ) -> Result<DeviceBuffer, String> {
        if !(1..=65535).contains(&m) || n == 0 || n > self.n || x.bytes != m * self.k * 2 {
            return Err("invalid BF16 dimensions in video projection".into());
        }
        let q = DeviceBuffer::new(m * self.k)?;
        let sx = DeviceBuffer::new(m * (self.k / self.group) * 4)?;
        let tmp = DeviceBuffer::new(m * self.rank * 4)?;
        let mut output = DeviceBuffer::new(m * n * 2)?;
        self.launch(x, 0, &mut output, m, n, &q, &sx, &tmp, kernel, None)?;
        Ok(output)
    }
    #[allow(clippy::too_many_arguments)]
    fn launch(
        &self,
        x: &DeviceBuffer,
        start: usize,
        output: &mut DeviceBuffer,
        m: usize,
        n: usize,
        q: &DeviceBuffer,
        sx: &DeviceBuffer,
        tmp: &DeviceBuffer,
        kernel: Kernel,
        events: Option<&[Out; 4]>,
    ) -> Result<(), String> {
        if !(1..=65535).contains(&m)
            || n == 0
            || n > self.n
            || start > 65535
            || x.bytes < (start + m) * self.k * 2
            || output.bytes < m * n * 2
            || q.bytes < m * self.k
            || sx.bytes < m * (self.k / self.group) * 4
            || tmp.bytes < m * self.rank * 4
        {
            return Err("insufficient video INT4 projection buffers".into());
        }
        if (self.scales_layout != ScaleLayout::Original && kernel != Kernel::PanelsQS)
            || self.kernel.packed_weights() != kernel.packed_weights()
            || (kernel.packed_weights() && n != self.n)
            || (kernel.activation_panels() && self.group != 256)
        {
            return Err("incompatible video projection storage or partial panel width".into());
        }
        let rc = unsafe {
            tela_video_int4(
                x.ptr.cast::<u16>().add(start * self.k).cast(),
                self.codes.ptr,
                self.scales.ptr,
                self.smooth.ptr,
                self.down.ptr,
                self.up.ptr,
                q.ptr,
                sx.ptr,
                tmp.ptr,
                output.ptr,
                m as i32,
                n as i32,
                self.k as i32,
                self.group as i32,
                self.rank as i32,
                kernel as i32,
                self.folded.into(),
                self.scales_layout as i32,
                events.map_or(std::ptr::null(), |v| v.as_ptr()),
            )
        };
        if rc != 0 {
            return Err(hip_error(rc));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tela_core::{safetensors::bf16_to_f32, video::VideoDit};
    fn bf(x: f32) -> u16 {
        (tela_core::to_bf16(x).to_bits() >> 16) as u16
    }
    fn read(b: &DeviceBuffer) -> Result<Vec<f32>, String> {
        let mut v = vec![0u16; b.bytes / 2];
        b.download(&mut v)?;
        Ok(v.into_iter().map(bf16_to_f32).collect())
    }

    // Simulate the writer and the consumer separately. All 1,505,280
    // unique FP16 entries per block must be read from their original index.
    #[test]
    fn compact_panel_waves_read_the_original_fragments() {
        for height in 1..=128 {
            let mut storage = [[usize::MAX; 2]; 128];
            for t in 0..256 {
                let row = t / 2;
                let f = t % 2;
                let dst = f ^ ((row / 4) & 1);
                assert_eq!(
                    std::mem::replace(&mut storage[row][dst], row.min(height - 1) * 2 + f),
                    usize::MAX
                );
            }
            for wave in 0..8 {
                for lane in 0..16 {
                    for f in 0..2 {
                        let slot = f ^ ((lane / 4) & 1);
                        for (first, count) in [(wave / 2 * 32, 2), (wave % 2 * 64, 4)] {
                            for j in 0..count {
                                let row = first + 16 * j + lane;
                                assert_eq!(storage[row][slot], row.min(height - 1) * 2 + f);
                            }
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn fast_scale_panels_and_wave_tail() {
        let mut entries = 0;
        for (_, n, k) in tela_core::video::LINEARS {
            let groups = k / 256;
            assert!(groups <= 56 && n % 128 == 0);
            let mut layout = vec![usize::MAX; n * groups];
            for (stripe, area) in layout.chunks_exact_mut(64 * groups).enumerate() {
                for (i, x) in area.iter_mut().enumerate() {
                    let col = 64 * stripe + (i % 64) / 4 + 16 * (i % 4);
                    *x = col * groups + i / 64;
                }
            }
            for col in 0..n {
                for g in 0..groups {
                    let base = (col / 64 * 64) * groups + g * 64 + (col % 16) * 4;
                    assert_eq!(layout[base + (col / 16) % 4], col * groups + g);
                    entries += 1;
                }
            }
        }
        assert_eq!(entries, 1_505_280);
        for m in [1usize, 31, 32, 33, 127, 128, 129, 2569, 2669, 4096] {
            for start in (0..m).step_by(128) {
                let height = (m - start).min(128);
                for wave in 0..8 {
                    let fr = wave / 2 * 32;
                    let broadcast: [usize; 32] =
                        std::array::from_fn(|lane| start + (fr + lane).min(height - 1));
                    for lane in 0..32 {
                        for i in 0..2 {
                            for u in 0..8 {
                                let old = (start + fr + 16 * i + 2 * u + lane / 16).min(m - 1);
                                assert_eq!(broadcast[16 * i + 2 * u + lane / 16], old);
                            }
                        }
                    }
                }
            }
        }
    }
    #[test]
    #[ignore = "read-only TELA_VIDEO_DIT scale inventory, no GPU"]
    fn full_scale_inventory() -> Result<(), Box<dyn std::error::Error>> {
        let st = MappedSafeTensors::open(std::env::var("TELA_VIDEO_DIT")?)?;
        let model = VideoDit::inspect(&st)?;
        let mut total = 0usize;
        for p in &model.layers {
            assert_eq!(p.group, 256);
            assert_eq!(p.n % 128, 0);
            let groups = p.k / p.group;
            let src = st.bytes(&format!("{}.w_scale", p.prefix))?;
            let words = src
                .chunks_exact(2)
                .map(|v| u16::from_le_bytes([v[0], v[1]]))
                .collect::<Vec<_>>();
            assert_eq!(words.len(), p.n * groups);
            assert!(words.iter().all(|v| v & 0x7c00 != 0x7c00));
            let mut packed = Vec::with_capacity(words.len());
            for stripe in words.chunks_exact(64 * groups) {
                for group in 0..groups {
                    for lane in 0..16 {
                        for j in 0..4 {
                            packed.push(stripe[(lane + 16 * j) * groups + group]);
                        }
                    }
                }
            }
            assert_eq!(packed.len(), words.len());
            for (i, &word) in words.iter().enumerate() {
                let (col, g) = (i / groups, i % groups);
                let index = col / 64 * (64 * groups) + 64 * g + 4 * (col % 16) + (col % 64) / 16;
                assert_eq!(packed[index], word);
            }
            total += words.len();
        }
        assert_eq!(total, 75_264_000);
        eprintln!(
            "INT4 scale matrices={} values={total} exact=true",
            model.layers.len()
        );
        Ok(())
    }
    #[test]
    fn packed_nibble_permutation() {
        // Exercise every sequence of four low nibbles in both byte
        // positions. The other nibble is its complement, so swapping
        // sources or crossing a byte boundary cannot go unnoticed.
        for word in 0..=u16::MAX {
            let bytes: [u8; 4] = std::array::from_fn(|i| {
                let v = ((word >> (i * 4)) & 15) as u8;
                v | ((15 - v) << 4)
            });
            let packed = u32::from_le_bytes(bytes);
            let expand = |p: u32| (((p & 0x0f0f0f0f) + 0x78787878) ^ 0x78787878).to_le_bytes();
            let src = [expand(packed), expand(packed >> 4)].concat();
            for (i, select) in [0x05010400u32, 0x07030602]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .enumerate()
            {
                let n = (packed >> (4 * i)) & 15;
                let expected = if n < 8 { n as i8 } else { n as i8 - 16 };
                assert_eq!(
                    src[select as usize] as i8, expected,
                    "word={word} nibble={i}"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires a ROCm GPU"]
    fn signed_groups_and_compensation() -> Result<(), String> {
        crate::select_device(0)?;
        // Two impulses produce constant Walsh rows. Choose exact powers of two
        // for the group scales; signed alternating nibbles test sign extension.
        for group in [64, 128, 256] {
            let (n, k, rank) = (5, group * 2, 8);
            let mut x = vec![0u16; k * 3];
            x[0] = bf(2.);
            x[group] = bf(1.);
            x[k + 1] = bf(2.); // alternating Walsh signs distinguish low and high nibbles
            let mut down = vec![0u16; k * rank];
            down[0] = bf(2.);
            let mut up = vec![0u16; n * rank];
            up[0] = bf(3.);
            let mut codes = vec![0u8; n * k / 2];
            codes[k / 2..k / 2 + group / 2].fill(0x78);
            codes[k..k + group / 2].fill(0x11);
            codes[3 * k / 2 + group / 2..2 * k].fill(0xff);
            codes[2 * k..].fill(0x87);
            let weights = VideoLinear {
                branch: None,
                folded: false,
                scales_layout: ScaleLayout::Original,
                kernel: Kernel::Wmma,
                n,
                k,
                rank,
                group,
                codes: DeviceBuffer::upload(&codes)?,
                scales: DeviceBuffer::upload(&[0x3c00u16, 0x4000].repeat(n))?,
                smooth: DeviceBuffer::upload(&vec![bf(2.); k])?,
                down: DeviceBuffer::upload(&down)?,
                up: DeviceBuffer::upload(&up)?,
            };
            let x = DeviceBuffer::upload(&x)?;
            let output = read(&weights.forward(&x, 3)?)?;
            let oracle = read(&weights.run(&x, 3, n, Kernel::Oracle)?)?;
            assert_eq!(output, oracle);
            let root = (group as f32).sqrt();
            for (a, b) in output[..n].iter().zip([6., -root / 2., root, -root, -root]) {
                assert!((*a - b).abs() < 0.04, "g={group} got {a} expected {b}");
            }
            assert!(output[n + 1] < 0. && output[n + 4] > 0.);
            assert_eq!(&output[2 * n..], &[0.; 5]);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a ROCm GPU"]
    fn partial_wmma_tiles() -> Result<(), String> {
        crate::select_device(0)?;
        for (m, n, group) in [
            (1, 1, 64),
            (17, 33, 128),
            (63, 65, 256),
            (65, 129, 256),
            (71, 127, 64),
        ] {
            let k = group * 3;
            let rank = 8;
            let weights = VideoLinear {
                branch: None,
                folded: false,
                scales_layout: ScaleLayout::Original,
                kernel: Kernel::Wmma,
                n,
                k,
                group,
                rank,
                codes: DeviceBuffer::upload(
                    &(0..n * k / 2)
                        .map(|i| ((i * 73 + 17) % 256) as u8)
                        .collect::<Vec<_>>(),
                )?,
                scales: DeviceBuffer::upload(&[0x3c00u16, 0x3800, 0x3400].repeat(n))?,
                smooth: DeviceBuffer::upload(&vec![bf(1.); k])?,
                down: DeviceBuffer::upload(&vec![bf(0.); k * rank])?,
                up: DeviceBuffer::upload(&vec![bf(0.); n * rank])?,
            };
            let input = DeviceBuffer::upload(
                &(0..m * k)
                    .map(|i| bf(((i * 7 % 29) as f32 - 14.) / 16.))
                    .collect::<Vec<_>>(),
            )?;
            let result = read(&weights.forward(&input, m)?)?;
            let oracle = read(&weights.run(&input, m, n, Kernel::Oracle)?)?;
            assert_eq!(result, oracle, "{m}x{n} group={group}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "idle gfx1100, real FL2VA INT4 weights; no sampling"]
    fn presmoothed_rank_compensation() -> Result<(), Box<dyn std::error::Error>> {
        crate::select_device(0)?;
        let st = MappedSafeTensors::open(std::env::var("TELA_VIDEO_DIT")?)?;
        let model = VideoDit::inspect(&st)?;
        for p in &model.layers[..4] {
            let mut w = VideoLinear::upload_with(&st, p, Kernel::PanelsQS)?;
            let bytes = w.device_bytes();
            let rows = [1, 17, 257];
            let inputs = rows
                .map(|m| {
                    DeviceBuffer::upload(
                        &(0..m * p.k)
                            .map(|j| bf(((j * 11 % 193) as f32 - 96.) / 64.))
                            .collect::<Vec<_>>(),
                    )
                })
                .into_iter()
                .collect::<Result<Vec<_>, _>>()?;
            let before = rows
                .iter()
                .zip(&inputs)
                .map(|(&m, x)| read(&w.run(x, m, p.n, w.kernel)?))
                .collect::<Result<Vec<_>, _>>()?;
            w.smooth_down()?;
            assert_eq!(bytes, w.device_bytes());
            assert!(w.smooth_down().is_err());
            for ((m, r), x) in rows.into_iter().zip(before).zip(&inputs) {
                let v = read(&w.run(x, m, p.n, w.kernel)?)?;
                assert!(v
                    .iter()
                    .zip(r)
                    .all(|(l, r)| l.is_finite() && l.to_bits() == r.to_bits()));
            }
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires an idle ROCm GPU and TELA_VIDEO_DIT"]
    fn real_video_projections() -> Result<(), Box<dyn std::error::Error>> {
        crate::select_device(0)?;
        let st = MappedSafeTensors::open(std::env::var("TELA_VIDEO_DIT")?)?;
        let model = VideoDit::inspect(&st)?;
        let mut seed = 71u32;
        let mut worst = 0f64;
        for p in model
            .layers
            .iter()
            .take(4)
            .chain(model.layers.iter().rev().take(4))
        {
            let layer = VideoLinear::upload(&st, p)?;
            let m = 3;
            let sample = 65;
            let x: Vec<_> = (0..m * p.k)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    bf(((seed >> 16) as f32 - 32768.) / 32768.)
                })
                .collect();
            let input = DeviceBuffer::upload(&x)?;
            let out = read(&layer.forward(&input, m)?)?;
            let raw;
            let reference = if layer.kernel.packed_weights() {
                raw = VideoLinear::upload_with(&st, p, Kernel::Wmma)?;
                &raw
            } else {
                &layer
            };
            let expected = read(&reference.run(&input, m, sample, Kernel::Oracle)?)?;
            assert!(out.iter().all(|v| v.is_finite()));
            let (mut sq, mut norm, mut abs, mut exact) = (0., 0., 0f64, 0);
            for (&v, &r) in out
                .chunks_exact(p.n)
                .flat_map(|row| &row[..sample])
                .zip(&expected)
            {
                assert!(r.is_finite());
                let d = (v as f64) - (r as f64);
                norm += (r as f64).powi(2);
                sq += d * d;
                abs = abs.max(d.abs());
                exact += usize::from(v == r);
            }
            assert!(norm > 0.);
            let rel = (sq / norm).sqrt();
            eprintln!(
                "{} {m}x{}x{} group={} rank={} rel_l2={rel:.8e} max_abs={abs:.8e} exact={exact}/{}",
                p.prefix,
                p.n,
                p.k,
                p.group,
                p.rank,
                expected.len()
            );
            worst = worst.max(rel);
        }
        assert!(worst < 0.01, "maximum relative L2 {worst}");
        Ok(())
    }
}

#[cfg(test)]
mod perf {
    use super::*;
    use std::env;
    use std::ptr::null_mut;
    use tela_core::video::{Geometry, VideoDit};

    extern "C" {
        fn hipEventCreate(event: *mut Out) -> i32;
        fn hipEventDestroy(event: Out) -> i32;
        fn hipEventSynchronize(event: Out) -> i32;
        fn hipEventElapsedTime(ms: *mut f32, a: Out, b: Out) -> i32;
    }
    fn checked(rc: i32) -> Result<(), String> {
        if rc == 0 {
            Ok(())
        } else {
            Err(hip_error(rc))
        }
    }
    struct Events([Out; 4]);
    impl Events {
        fn new() -> Result<Self, String> {
            let mut events = Self([null_mut(); 4]);
            for e in &mut events.0 {
                checked(unsafe { hipEventCreate(e) })?;
            }
            Ok(events)
        }
        fn timings(&self) -> Result<[f32; 4], String> {
            checked(unsafe { hipEventSynchronize(self.0[3]) })?;
            let mut ms = [0f32; 4];
            for (i, (a, b)) in [(0, 1), (1, 2), (2, 3), (0, 3)].into_iter().enumerate() {
                checked(unsafe { hipEventElapsedTime(&mut ms[i], self.0[a], self.0[b]) })?;
            }
            Ok(ms)
        }
    }
    impl Drop for Events {
        fn drop(&mut self) {
            for &e in &self.0 {
                if !e.is_null() {
                    unsafe {
                        hipEventDestroy(e);
                    }
                }
            }
        }
    }
    fn assert_same(a: &DeviceBuffer, b: &DeviceBuffer, name: &str) -> Result<(), String> {
        assert_eq!(a.bytes, b.bytes);
        let mut l = vec![0u8; a.bytes.min(4 << 20)];
        let mut r = vec![0u8; l.len()];
        for start in (0..a.bytes).step_by(l.len()) {
            let count = l.len().min(a.bytes - start);
            a.download_at(start, &mut l[..count])?;
            b.download_at(start, &mut r[..count])?;
            if let Some(i) = l[..count].iter().zip(&r).position(|(a, b)| a != b) {
                return Err(format!(
                    "{name} mismatch at byte {}: {} vs {}",
                    start + i,
                    l[i],
                    r[i]
                ));
            }
            if name == "output"
                && l[..count]
                    .chunks_exact(2)
                    .any(|p| u16::from_le_bytes([p[0], p[1]]) & 0x7f80 == 0x7f80)
            {
                return Err("nonfinite projection result".into());
            }
        }
        Ok(())
    }
    struct Buffers {
        q: DeviceBuffer,
        scale: DeviceBuffer,
        rank: DeviceBuffer,
        y: DeviceBuffer,
    }
    impl Buffers {
        fn new(w: &VideoLinear, m: usize) -> Result<Self, String> {
            Ok(Self {
                q: DeviceBuffer::new(m * w.k)?,
                scale: DeviceBuffer::new(m * (w.k / w.group) * 4)?,
                rank: DeviceBuffer::new(m * w.rank * 4)?,
                y: DeviceBuffer::new(m * w.n * 2)?,
            })
        }
    }
    fn compare(
        w: &VideoLinear,
        input: &DeviceBuffer,
        m: usize,
        repeats: usize,
        candidate: Kernel,
    ) -> Result<(), String> {
        let mut work = [Buffers::new(w, m)?, Buffers::new(w, m)?];
        let events = Events::new()?;
        let mut times = [
            [const { Vec::<f32>::new() }; 4],
            [const { Vec::<f32>::new() }; 4],
        ];
        let kernels = [Kernel::Wmma, candidate];
        for i in 0..=repeats {
            for j in [i % 2, 1 - i % 2] {
                let b = &mut work[j];
                w.launch(
                    input,
                    0,
                    &mut b.y,
                    m,
                    w.n,
                    &b.q,
                    &b.scale,
                    &b.rank,
                    kernels[j],
                    Some(&events.0),
                )?;
                let t = events.timings()?;
                if i > 0 {
                    for (values, ms) in times[j].iter_mut().zip(t) {
                        values.push(ms);
                    }
                }
            }
            if i == 0 || i == repeats {
                let [a, b] = &work;
                assert_same(&a.q, &b.q, "quantized input")?;
                assert_same(&a.scale, &b.scale, "scales")?;
                assert_same(&a.rank, &b.rank, "low rank")?;
                assert_same(&a.y, &b.y, "output")?;
            }
        }
        if repeats > 0 {
            for (kernel, phases) in kernels.into_iter().zip(times) {
                let [prep, down, gemm, total] = phases.map(|mut v| {
                    v.sort_by(f32::total_cmp);
                    v[repeats / 2]
                });
                eprintln!("{kernel:?} m={m} n={} k={} prepare_ms={prep:.4} down_ms={down:.4} gemm_up_ms={gemm:.4} total_ms={total:.4} exact=true",w.n,w.k);
            }
        }
        Ok(())
    }
    fn values(n: usize, seed: &mut u32) -> Vec<u16> {
        (0..n)
            .map(|_| {
                *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (tela_core::to_bf16(((*seed >> 16) as f32 - 32768.) / 16384.).to_bits() >> 16)
                    as u16
            })
            .collect()
    }
    // Independent byte-by-byte model of the panel layout. Decode each
    // original nibble and pair channel i with i+4 rather than its neighbour.
    fn panel_reference(data: &[u8], n: usize, k: usize) -> Vec<u8> {
        let mut result = Vec::with_capacity(n * k / 2);
        for base in (0..n).step_by(128) {
            for start in (0..k).step_by(32) {
                for row in base..n.min(base + 128) {
                    for run in (start..start + 32).step_by(8) {
                        for j in 0..4 {
                            let nibble =
                                |pos: usize| (data[(row * k + pos) / 2] >> (4 * (pos % 2))) & 15;
                            result.push(nibble(run + j) | (nibble(run + j + 4) << 4));
                        }
                    }
                }
            }
        }
        result
    }
    #[test]
    fn panel_address_and_signed_decode() {
        for n in [1usize, 63, 127, 128, 129, 257] {
            let k = 768;
            let raw: Vec<_> = (0..n * k / 2)
                .map(|i| ((i * 73 + 17) ^ (i >> 7)) as u8)
                .collect();
            let expected = panel_reference(&raw, n, k);
            assert_eq!(raw.len(), expected.len());
            for row in 0..n {
                let base = row / 128 * 128;
                for col in 0..k {
                    let off = base * k / 2
                        + (col / 32) * (n - base).min(128) * 16
                        + (row - base) * 16
                        + (col % 32) / 8 * 4
                        + col % 4;
                    let got = (expected[off] >> (4 * ((col / 4) % 2))) & 15;
                    assert_eq!(got, (raw[(row * k + col) / 2] >> (4 * (col % 2))) & 15);
                }
            }
        }
    }
    // Validate in panel traversal order, independently of the writer's
    // address formula. Short M tiles are dense: no hidden padding.
    fn verify_panel<T: Eq>(
        plain: &[T],
        panel: &[T],
        m: usize,
        k: usize,
        span: usize,
    ) -> Result<(), String> {
        if m == 0
            || k == 0
            || span == 0
            || k % span != 0
            || plain.len() != m * k
            || panel.len() != plain.len()
        {
            return Err("invalid activation panel extent".into());
        }
        let mut dst = 0;
        for first in (0..m).step_by(128) {
            for c in (0..k).step_by(span) {
                for row in first..(first + 128).min(m) {
                    let src = row * k + c;
                    if plain[src..src + span] != panel[dst..dst + span] {
                        return Err(format!(
                            "activation panel mismatch row={row} channel={c} dst={dst}"
                        ));
                    }
                    dst += span;
                }
            }
        }
        assert_eq!(dst, panel.len());
        Ok(())
    }
    #[test]
    fn activation_panel_addresses() -> Result<(), String> {
        for m in [1usize, 9, 127, 128, 129, 2569, 4096] {
            for (k, span) in [(768, 32), (56, 1)] {
                let plain = (0..m * k).collect::<Vec<_>>();
                let mut panel = vec![usize::MAX; m * k];
                for (i, &value) in plain.iter().enumerate() {
                    let (row, c) = (i / k, i % k);
                    let first = row & !127;
                    let dst = first * k
                        + c / span * span * (m - first).min(128)
                        + (row - first) * span
                        + c % span;
                    assert_eq!(std::mem::replace(&mut panel[dst], value), usize::MAX);
                }
                verify_panel(&plain, &panel, m, k, span)?;
                *panel.last_mut().unwrap() = usize::MAX;
                assert!(verify_panel(&plain, &panel, m, k, span).is_err());
            }
        }
        Ok(())
    }
    // prepare256 stores eight bytes per lane. Model the WMMA consumer's
    // 16-byte loads independently, including its replicated final live row.
    // Check the actual three input widths and the ragged five-second tile.
    #[test]
    fn five_second_activation_readback_addresses() {
        for m in [1usize, 9, 127, 128, 129, 2569, 4096] {
            for k in [5376usize, 7168, 14336] {
                let groups = k / 256;
                for first in (0..m).step_by(128) {
                    let height = 128.min(m - first);
                    for tid in 0..256 {
                        let row = (first + tid / 2).min(m - 1);
                        let vec = first * (k / 16) + 2 * (tid / 2).min(height - 1) + tid % 2;
                        for next in (0..k / 16).step_by(2) {
                            let read = (vec + next * height) * 16;
                            assert!(read + 16 <= m * k);
                            for byte in [0, 8] {
                                let base = row * k + (next + tid % 2) * 16 + byte;
                                let c = base % k;
                                let write = first * k
                                    + (c & !31) * height
                                    + ((base / k) & 127) * 32
                                    + (c & 31);
                                assert_eq!(write, read + byte);
                            }
                        }
                        for g in 0..groups {
                            let read = first * groups + g * height + (tid / 2).min(height - 1);
                            let base = row * k + g * 256;
                            let write =
                                first * groups + (base % k / 256) * height + (base / k & 127);
                            assert_eq!(write, read);
                            assert!(read < m * groups);
                        }
                    }
                }
            }
        }
    }

    fn verify_buffers(
        a: &Buffers,
        b: &Buffers,
        kernel: Kernel,
        m: usize,
        k: usize,
    ) -> Result<(), String> {
        if kernel.activation_panels() {
            let mut raw = vec![0u8; m * k];
            let mut got = vec![0u8; m * k];
            a.q.download(&mut raw)?;
            b.q.download(&mut got)?;
            verify_panel(&raw, &got, m, k, 32)?;
        } else {
            assert_same(&a.q, &b.q, "quantized input")?;
        }
        if kernel == Kernel::PanelsQS {
            let mut raw = vec![0u32; m * (k / 256)];
            let mut got = vec![0u32; raw.len()];
            a.scale.download(&mut raw)?;
            b.scale.download(&mut got)?;
            verify_panel(&raw, &got, m, k / 256, 1)?;
        } else {
            assert_same(&a.scale, &b.scale, "scales")?;
        }
        assert_same(&a.rank, &b.rank, "low rank")?;
        assert_same(&a.y, &b.y, "output")
    }
    const ACTIVATIONS: [Kernel; 3] = [Kernel::Panels, Kernel::PanelsQ, Kernel::PanelsQS];
    #[test]
    #[ignore = "idle gfx1100, no model"]
    fn activation_edges() -> Result<(), String> {
        crate::select_device(0)?;
        let mut seed = 12345;
        for (m, n, group, rank) in [
            (1, 1, 256, 8),
            (3, 31, 256, 16),
            (9, 256, 256, 32),
            (95, 256, 256, 32),
            (96, 256, 256, 32),
            (97, 256, 256, 32),
            (127, 129, 256, 64),
            (128, 257, 256, 32),
            (129, 128, 256, 8),
            (257, 127, 256, 16),
            (2569, 256, 256, 32),
            (33, 65, 128, 32),
            (7, 64, 64, 8),
        ] {
            let k = group * 3;
            let raw = DeviceBuffer::upload(
                &(0..n * k / 2)
                    .map(|i| ((i * 73 + 17) ^ (i >> 6)) as u8)
                    .collect::<Vec<_>>(),
            )?;
            let w = VideoLinear {
                branch: None,
                folded: false,
                scales_layout: ScaleLayout::Original,
                kernel: Kernel::Panels,
                n,
                k,
                group,
                rank,
                codes: VideoLinear::pack_codes(&raw, n, k)?,
                scales: DeviceBuffer::upload(&[0x3c00u16, 0x3800, 0x3400].repeat(n))?,
                smooth: DeviceBuffer::upload(
                    &(0..k)
                        .map(|i| 0x3f01u16 + (i % 256) as u16)
                        .collect::<Vec<_>>(),
                )?,
                down: DeviceBuffer::upload(&values(k * rank, &mut seed))?,
                up: DeviceBuffer::upload(&values(n * rank, &mut seed))?,
            };
            let start = 3;
            let mut input = values((start + m) * k, &mut seed);
            input[start * k..start * k + group].fill(0);
            let input = DeviceBuffer::upload(&input)?;
            let guarded = |bytes| -> Result<DeviceBuffer, String> {
                let b = DeviceBuffer::new(bytes + 256)?;
                b.write_at(bytes, &[0x5a; 256])?;
                Ok(b)
            };
            let mut reference = None;
            for kernel in ACTIVATIONS {
                let mut b = Buffers {
                    q: guarded(m * k)?,
                    scale: guarded(m * 3 * 4)?,
                    rank: guarded(m * rank * 4)?,
                    y: guarded(m * n * 2)?,
                };
                let rc = w.launch(
                    &input, start, &mut b.y, m, n, &b.q, &b.scale, &b.rank, kernel, None,
                );
                if group != 256 && kernel.activation_panels() {
                    assert!(rc.is_err());
                    continue;
                }
                rc?;
                for buf in [&b.q, &b.scale, &b.rank, &b.y] {
                    let mut tail = [0u8; 256];
                    buf.download_at(buf.bytes - 256, &mut tail)?;
                    if tail != [0x5a; 256] {
                        return Err(format!("activation guard failed {kernel:?} m={m} n={n}"));
                    }
                }
                if let Some(a) = &reference {
                    verify_buffers(a, &b, kernel, m, k)?;
                } else {
                    reference = Some(b);
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an idle gfx1100 GPU"]
    fn pipeline_edges() -> Result<(), String> {
        crate::select_device(0)?;
        let mut seed = 12345;
        for (m, n, group, rank) in [
            (1, 1, 64, 8),
            (3, 31, 128, 16),
            (4, 32, 256, 32),
            (17, 33, 256, 64),
            (63, 65, 128, 32),
            (64, 64, 256, 32),
            (65, 129, 256, 32),
            (129, 127, 64, 8),
            (130, 257, 256, 32),
            (261, 256, 128, 16),
            // K = 768 and rank = 32. Exercise both sides of the folded
            // workspace threshold and row tails under the 4x4 schedule.
            (95, 256, 256, 32),
            (96, 256, 256, 32),
            (97, 256, 256, 32),
            (99, 256, 256, 32),
            (193, 257, 256, 64),
        ] {
            let k = group * 3;
            let mut w = VideoLinear {
                branch: None,
                folded: false,
                scales_layout: ScaleLayout::Original,
                kernel: Kernel::Wmma,
                n,
                k,
                group,
                rank,
                codes: DeviceBuffer::upload(
                    &(0..n * k / 2)
                        .map(|i| ((i * 73 + 17) % 256) as u8)
                        .collect::<Vec<_>>(),
                )?,
                scales: DeviceBuffer::upload(&[0x3c00u16, 0x3800, 0x3400].repeat(n))?,
                smooth: DeviceBuffer::upload(
                    &(0..k)
                        .map(|i| 0x3f01u16 + (i % 256) as u16)
                        .collect::<Vec<_>>(),
                )?,
                down: DeviceBuffer::upload(&values(k * rank, &mut seed))?,
                up: DeviceBuffer::upload(&values(n * rank, &mut seed))?,
            };
            let mut input = values(m * k, &mut seed);
            input[..group].fill(0);
            let input = DeviceBuffer::upload(&input)?;
            compare(&w, &input, m, 0, Kernel::Pipeline)?;
            compare(&w, &input, m, 0, Kernel::Wide)?;
            compare(&w, &input, m, 0, Kernel::Vector)?;
            compare(&w, &input, m, 0, Kernel::Rank4x4)?;
            let original = w.forward(&input, m)?;
            let packed = VideoLinear::pack_codes(&w.codes, n, k)?;
            let mut actual = vec![0u8; packed.bytes];
            packed.download(&mut actual)?;
            let mut source = vec![0u8; w.codes.bytes];
            w.codes.download(&mut source)?;
            assert_eq!(actual, panel_reference(&source, n, k));
            w.codes = packed;
            w.kernel = Kernel::Panels;
            let panel = w.forward(&input, m)?;
            assert_same(&original, &panel, "output")?;
            assert!(w.run(&input, m, n, Kernel::Vector).is_err());
        }
        Ok(())
    }
    // HIP can return a successful call with an unresolved interval. Retry a
    // whole rotation, not only the slow or fast kernel. Preserve the raw
    // timings in stderr and fail closed on repeated misses or nonfinite data.
    fn resolved(
        times: &[f64],
        misses: &mut usize,
        label: impl std::fmt::Display,
    ) -> Result<bool, String> {
        if times.iter().all(|&ms| ms.is_finite() && ms > 0.) {
            return Ok(true);
        }
        if !times.contains(&0.)
            || times.iter().any(|&ms| !ms.is_finite() || ms < 0.)
            || *misses >= 5
        {
            return Err(format!(
                "invalid HIP interval {label} ms={times:?} after {misses} retries"
            ));
        }
        *misses += 1;
        eprintln!("unresolved HIP interval {label} ms={times:?} retry={misses}");
        Ok(false)
    }
    #[test]
    fn retry_only_unresolved_event_rounds() {
        let mut misses = 0;
        assert!(resolved(&[0.1, 0.2, 0.3, 0.6], &mut misses, "events").unwrap());
        for bad in [-1., f64::NAN, f64::INFINITY] {
            assert!(resolved(&[bad, 0.], &mut misses, "events").is_err());
        }
        assert_eq!(misses, 0);
        for _ in 0..5 {
            assert!(!resolved(&[0., 0.2, 0.3, 0.5], &mut misses, "events").unwrap());
        }
        assert!(resolved(&[0.], &mut misses, "events").is_err());
        assert!(resolved(&[0.1], &mut misses, "events").unwrap());
    }
    /// Compare just the packed scale change against the existing fast preset.
    /// Alternate order, reuse all buffers, and exclude transfers from the timers.
    #[test]
    #[ignore = "idle gfx1100, TELA_VIDEO_DIT, first four real projections"]
    fn fast_scale_projection_parity() -> Result<(), Box<dyn std::error::Error>> {
        use crate::events::stats;
        if env::var_os("TELA_BLOCK_TRACE").is_some() || env::var_os("TELA_SYNC_BLOCK").is_some() {
            return Err("disable block tracing for GPU intervals".into());
        }
        crate::select_device(0)?;
        let st = MappedSafeTensors::open(env::var("TELA_VIDEO_DIT")?)?;
        let model = VideoDit::inspect(&st)?;
        let rows = Geometry::new(1312, 736, 120)?.target_rows() + 132;
        let mut seed = 435040828u32;
        let mut totals = [0.; 2];
        let events = crate::events::Events::<2>::new()?;
        let mut pack_ms = 0.;
        for p in &model.layers[..4] {
            let mut old = VideoLinear::upload_with(&st, p, Kernel::PanelsQS)?;
            let mut fast = VideoLinear::upload_with(&st, p, Kernel::PanelsQS)?;
            old.smooth_down()?;
            fast.smooth_down()?;
            let mut pack_tries = 0;
            let pack = loop {
                events.mark(0)?;
                fast.pack_scales(false)?;
                events.mark(1)?;
                events.finish()?;
                match events.raw_ms(0, 1)? {
                    ms if ms.is_finite() && ms > 0. => break ms,
                    ms if ms.is_finite() && pack_tries < 5 => {
                        pack_tries += 1;
                        eprintln!("discarding nonpositive scale packing interval {ms} ms, retry {pack_tries}");
                        fast = VideoLinear::upload_with(&st, p, Kernel::PanelsQS)?;
                        fast.smooth_down()?;
                    }
                    ms => return Err(format!("invalid scale packing interval {ms} ms").into()),
                }
            };
            pack_ms += pack;
            assert!(fast.pack_scales(false).is_err());
            assert_eq!(old.device_bytes(), fast.device_bytes());
            let mut raw = vec![0u16; old.scales.bytes / 2];
            let mut packed = raw.clone();
            old.scales.download(&mut raw)?;
            fast.scales.download(&mut packed)?;
            let groups = p.k / 256;
            for col in 0..p.n {
                for g in 0..groups {
                    let dst = (col / 64 * 64) * groups + g * 64 + (col % 16) * 4 + (col / 16) % 4;
                    assert_eq!(packed[dst], raw[col * groups + g]);
                }
            }
            for m in [1, 17, 129, rows % 4096, 4096] {
                let input = DeviceBuffer::upload(&values(m * p.k, &mut seed))?;
                let mut work = [Buffers::new(&old, m)?, Buffers::new(&fast, m)?];
                let mut times: [Vec<f64>; 2] = Default::default();
                let measured = m >= 256;
                let runs = if measured { 24 } else { 1 };
                let mut rep = 0;
                let mut retries = 0;
                while rep < runs {
                    let mut pair = [0.; 2];
                    for i in [rep % 2, 1 - rep % 2] {
                        let b = &mut work[i];
                        let layer = if i == 0 { &old } else { &fast };
                        events.mark(0)?;
                        layer.launch(
                            &input,
                            0,
                            &mut b.y,
                            m,
                            p.n,
                            &b.q,
                            &b.scale,
                            &b.rank,
                            Kernel::PanelsQS,
                            None,
                        )?;
                        events.mark(1)?;
                        events.finish()?;
                        if measured {
                            pair[i] = events.ms(0, 1)?;
                        }
                    }
                    if measured && !resolved(&pair, &mut retries, &p.prefix)? {
                        continue;
                    }
                    if rep == 0 || rep + 1 == runs {
                        assert_same(&work[0].y, &work[1].y, "output")?;
                    }
                    if rep >= 4 {
                        for i in 0..2 {
                            times[i].push(pair[i]);
                        }
                    }
                    rep += 1;
                }
                if measured {
                    let reps = if m == 4096 { rows / 4096 } else { 1 };
                    let results = times.each_ref().map(|v| stats(v));
                    for i in 0..2 {
                        totals[i] += reps as f64 * results[i]["median"].as_f64().unwrap();
                    }
                    eprintln!(
                        "TPES_VIDEO_SCALES {}",
                        serde_json::json!({"rows":rows,"m":m,"n":p.n,"k":p.k,"repeats":reps,"before_ms":results[0],"after_ms":results[1],"retries":retries,"exact":true})
                    );
                }
            }
        }
        eprintln!(
            "TPES_VIDEO_SCALES_ESTIMATE {}",
            serde_json::json!({"weighted_before_ms":totals[0],"weighted_after_ms":totals[1],"pack_once_ms":pack_ms,"rows":rows,"exact":true})
        );
        Ok(())
    }
    #[test]
    #[ignore = "idle gfx1100, TELA_VIDEO_DIT, glass projection shapes"]
    fn compact_projection_pair() -> Result<(), Box<dyn std::error::Error>> {
        use crate::events::stats;
        crate::select_device(0)?;
        let st = MappedSafeTensors::open(env::var("TELA_VIDEO_DIT")?)?;
        let model = VideoDit::inspect(&st)?;
        let rows = Geometry::new(1312, 736, 120)?.target_rows() + 132;
        let mut seed = 435040828u32;
        let timer = crate::events::Events::<2>::new()?;
        let mut estimates = [0.; 2];
        let mut wall = [0.; 2];
        for (idx, p) in model.layers.iter().take(4).enumerate() {
            let mut w = VideoLinear::upload_with(&st, p, Kernel::PanelsQS)?;
            w.smooth_down()?;
            w.pack_scales(false)?;
            for m in [1, 17, 127, 128, 129, rows % 4096, 4096] {
                let x = DeviceBuffer::upload(&values((m + 3) * p.k, &mut seed))?;
                let mut work = [Buffers::new(&w, m)?, Buffers::new(&w, m)?];
                let mut times: [Vec<f64>; 2] = Default::default();
                let mut host: [Vec<f64>; 2] = Default::default();
                let runs = if m >= 256 { 24 } else { 1 };
                for rep in 0..runs {
                    for i in [rep % 2, 1 - rep % 2] {
                        let b = &mut work[i];
                        w.compact_probe(i == 1);
                        crate::try_device_wait()?;
                        let start = std::time::Instant::now();
                        timer.mark(0)?;
                        w.launch(
                            &x,
                            3,
                            &mut b.y,
                            m,
                            p.n,
                            &b.q,
                            &b.scale,
                            &b.rank,
                            Kernel::PanelsQS,
                            None,
                        )?;
                        timer.mark(1)?;
                        timer.finish()?;
                        let elapsed = start.elapsed().as_secs_f64() * 1000.;
                        if rep >= 4 {
                            let ms = timer.ms(0, 1)?;
                            assert!(
                                ms > 0. && ms <= elapsed * 1.02 + 0.1,
                                "event {ms} wall {elapsed}"
                            );
                            times[i].push(ms);
                            host[i].push(elapsed);
                        }
                    }
                    if rep == 0 || rep + 1 == runs {
                        assert_same(&work[0].y, &work[1].y, "output")?;
                    }
                }
                if runs > 1 {
                    let event = times.each_ref().map(|v| stats(v));
                    let sync = host.each_ref().map(|v| stats(v));
                    let repeats = if m == 4096 { rows / 4096 } else { 1 };
                    for i in 0..2 {
                        estimates[i] += repeats as f64 * event[i]["median"].as_f64().unwrap();
                        wall[i] += repeats as f64 * sync[i]["median"].as_f64().unwrap();
                    }
                    let wins = host[0].iter().zip(&host[1]).filter(|(a, b)| b < a).count();
                    eprintln!(
                        "TPES_COMPACT_PAIR {}",
                        serde_json::json!({"projection":idx,"m":m,"n":p.n,"event_ms":event.each_ref().map(|v|&v["median"]),"wall_ms":sync.each_ref().map(|v|&v["median"]),"cv_pct":sync.each_ref().map(|v|&v["cv_pct"]),"wins":wins,"runs":20,"exact":true})
                    );
                }
            }
        }
        eprintln!(
            "TPES_COMPACT_ESTIMATE {}",
            serde_json::json!({"rows":rows,"event_ms":estimates,"wall_ms":wall,"exact":true})
        );
        Ok(())
    }
    // Use production tile sizes, including the final ragged slice. No
    // allocation, copy or output validation is inside the HIP event pairs.
    #[test]
    #[ignore = "requires idle gfx1100 and TELA_VIDEO_DIT"]
    fn five_second_rank_profile() -> Result<(), Box<dyn std::error::Error>> {
        five_second_projections(false)
    }
    #[test]
    #[ignore = "requires idle gfx1100 and TELA_VIDEO_DIT"]
    fn five_second_activation_profile() -> Result<(), Box<dyn std::error::Error>> {
        five_second_projections(true)
    }
    fn five_second_projections(activations: bool) -> Result<(), Box<dyn std::error::Error>> {
        use crate::events::stats;
        if env::var_os("TELA_BLOCK_TRACE").is_some() || env::var_os("TELA_SYNC_BLOCK").is_some() {
            return Err(
                "disable block tracing and synchronization for projection measurements".into(),
            );
        }
        crate::select_device(0)?;
        let st = MappedSafeTensors::open(env::var("TELA_VIDEO_DIT")?)?;
        let model = VideoDit::inspect(&st)?;
        let g = Geometry::new(1312, 736, 120)?;
        let rows = g.target_rows() + 32;
        let tile = 4096;
        let mut seed = 12345;
        let mut aggregate = [[0f64; 4]; 3];
        let events = Events::new()?;
        let repack = crate::events::Events::<2>::new()?;
        let kernels = if activations {
            ACTIVATIONS
        } else {
            [Kernel::Vector, Kernel::Rank4x4, Kernel::Panels]
        };
        let label = if activations {
            "TPES_VIDEO_ACTIVATION"
        } else {
            "TPES_VIDEO_RANK"
        };
        let mut pack_ms = 0.;
        let mut scratch = DeviceBuffer::new(
            tela_core::video::LINEARS
                .iter()
                .map(|(_, n, k)| n * k / 2)
                .max()
                .unwrap(),
        )?;
        for p in model.layers.iter().take(4) {
            let raw = (!activations)
                .then(|| VideoLinear::upload_with(&st, p, Kernel::Vector))
                .transpose()?;
            let mut packed =
                VideoLinear::upload_staged(&st, p, Kernel::Panels, None, Some(&mut scratch))?;
            if let Some(w) = &raw {
                assert_eq!(w.device_bytes(), packed.device_bytes());
                let mut pack_times = Vec::new();
                let mut pack_retries = 0;
                while pack_times.len() < 25 {
                    repack.mark(0)?;
                    VideoLinear::pack_into(&w.codes, &mut packed.codes, p.n, p.k)?;
                    repack.mark(1)?;
                    repack.finish()?;
                    let ms = repack.ms(0, 1)?;
                    if resolved(&[ms], &mut pack_retries, format_args!("{} pack", p.prefix))? {
                        pack_times.push(ms);
                    }
                }
                let packing = stats(&pack_times[5..]);
                pack_ms += packing["median"].as_f64().unwrap();
                eprintln!(
                    "TPES_VIDEO_PACK {}",
                    serde_json::json!({"projection":p.prefix,"bytes":packed.codes.bytes,"hip_ms":packing,"rejected_rounds":pack_retries})
                );
            } else if p.group != 256 {
                return Err("activation profile requires group 256".into());
            }
            let w = raw.as_ref().unwrap_or(&packed);
            for (m, count) in [(tile, rows / tile), (rows % tile, 1)] {
                if m == 0 {
                    continue;
                }
                let needed = m * (2 * p.k + 3 * (p.k + 4 * (p.k / p.group + p.rank) + 2 * p.n));
                if needed + (2 << 30) > crate::vram_info().0 as usize {
                    return Err("insufficient free VRAM".into());
                }
                let input = DeviceBuffer::upload(&values(m * p.k, &mut seed))?;
                let mut work = [
                    Buffers::new(w, m)?,
                    Buffers::new(w, m)?,
                    Buffers::new(w, m)?,
                ];
                let mut samples: [[Vec<f64>; 4]; 3] = Default::default();
                let mut rep = 0;
                let mut rejected_rounds = 0;
                while rep < 25 {
                    let mut rotation = [[0.; 4]; 3];
                    for offset in 0..3 {
                        let i = (rep + offset) % 3;
                        let b = &mut work[i];
                        let layer = if kernels[i].packed_weights() {
                            &packed
                        } else {
                            w
                        };
                        layer.launch(
                            &input,
                            0,
                            &mut b.y,
                            m,
                            w.n,
                            &b.q,
                            &b.scale,
                            &b.rank,
                            kernels[i],
                            Some(&events.0),
                        )?;
                        rotation[i] = events.timings()?.map(f64::from);
                    }
                    if !resolved(
                        rotation.as_flattened(),
                        &mut rejected_rounds,
                        format_args!(
                            "{} m={m} round={rep} {kernels:?} x [prepare,down,gemm,total]",
                            p.prefix
                        ),
                    )? {
                        continue;
                    }
                    if rep >= 5 {
                        for (kernel, times) in samples.iter_mut().zip(rotation) {
                            for (v, ms) in kernel.iter_mut().zip(times) {
                                v.push(ms);
                            }
                        }
                    }
                    if rep == 0 || rep == 24 {
                        let a = &work[0];
                        for (b, &kernel) in work[1..].iter().zip(&kernels[1..]) {
                            verify_buffers(a, b, kernel, m, w.k)?;
                        }
                    }
                    rep += 1;
                }
                for (i, kernel) in kernels.iter().enumerate() {
                    let [prep, down, gemm, total] = samples[i].each_ref().map(|v| stats(v));
                    for (dst, v) in aggregate[i].iter_mut().zip([&prep, &down, &gemm, &total]) {
                        *dst += v["median"].as_f64().unwrap() * count as f64;
                    }
                    eprintln!(
                        "{label} {}",
                        serde_json::json!({
                            "kernel":format!("{kernel:?}"),"projection":p.prefix,"rows":rows,"tile":m,"tiles":count,
                            "n":p.n,"k":p.k,"group":p.group,"rank":p.rank,"synthetic_input":true,"activation_bytes":m*p.k,"scale_bytes":m*(p.k/p.group)*4,"layout_checked":true,"verified_passes":2,
                            "warmup":5,"runs":20,"rejected_rounds":rejected_rounds,"exact":true,"prepare_ms":prep,"down_ms":down,"gemm_up_ms":gemm,"total_ms":total
                        })
                    );
                }
            }
        }
        for (i, kernel) in kernels.iter().enumerate() {
            let [prepare, down, gemm, total] = aggregate[i];
            if activations {
                eprintln!(
                    "TPES_VIDEO_ACTIVATION_ESTIMATE {}",
                    serde_json::json!({
                        "kernel":format!("{kernel:?}"),"rows":rows,"tile":tile,"source":"sum_of_weighted_tile_medians",
                        "prepare_ms":prepare,"down_ms":down,"gemm_up_ms":gemm,"projection_ms":total,"pack_included":false
                    })
                );
                continue;
            }
            let setup = if *kernel == Kernel::Panels {
                pack_ms
            } else {
                0.
            };
            eprintln!(
                "TPES_VIDEO_RANK_ESTIMATE {}",
                serde_json::json!({
                    "kernel":format!("{kernel:?}"),"rows":rows,"tile":tile,"source":"sum_of_weighted_tile_medians",
                    "pack_once_ms":setup,"down_ms":down,"gemm_up_ms":gemm,"projection_ms":total,
                    "projection_with_pack_amortized_over_25_steps_ms":total+setup/25.
                })
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an idle gfx1100 GPU and TELA_VIDEO_DIT"]
    fn projection_profile() -> Result<(), Box<dyn std::error::Error>> {
        crate::select_device(0)?;
        let st = MappedSafeTensors::open(env::var("TELA_VIDEO_DIT")?)?;
        let model = VideoDit::inspect(&st)?;
        let repeats = env::var("TELA_BENCH_REPEATS")
            .unwrap_or_else(|_| "5".into())
            .parse::<usize>()?;
        assert!((1..=21).contains(&repeats) && repeats % 2 == 1);
        let frames = env::var("TELA_BENCH_FRAMES").unwrap_or_else(|_| "24,120".into());
        let mut seed = 12345;
        for f in frames.split(',') {
            let g = Geometry::new(1312, 736, f.trim().parse()?)?;
            let m = g.target_rows() + 8;
            assert!(m <= 65535);
            for p in model.layers.iter().take(4) {
                let w = VideoLinear::upload_with(&st, p, Kernel::Vector)?;
                let needed = m * (2 * p.k + 2 * (p.k + 4 * (p.k / p.group + p.rank) + 2 * p.n));
                if needed + (2 << 30) > crate::vram_info().0 as usize {
                    return Err("insufficient free VRAM for projection comparison".into());
                }
                let input = DeviceBuffer::upload(&values(m * p.k, &mut seed))?;
                eprintln!(
                    "{} 1312x736 frames={f} padded={} rows={m}",
                    p.prefix, g.frames
                );
                compare(&w, &input, m, repeats, Kernel::Pipeline)?;
                compare(&w, &input, m, repeats, Kernel::Wide)?;
                compare(&w, &input, m, repeats, Kernel::Vector)?;
            }
        }
        Ok(())
    }
}
