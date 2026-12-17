use super::{BlockModulation, DeviceBuffer, HIDDEN};

const PARTS: usize = 6;
const STRIDE: usize = HIDDEN * PARTS;

fn slot_size(table: &[f32]) -> Result<usize, String> {
    if table.is_empty() || table.len() % STRIDE != 0 {
        return Err("invalid AdaLN table length".into());
    }
    Ok(table.len() / PARTS)
}
fn gather(table: &[f32], part: usize, dst: &mut [f32]) {
    for (row, out) in table.chunks_exact(STRIDE).zip(dst.chunks_exact_mut(HIDDEN)) {
        out.copy_from_slice(&row[part * HIDDEN..(part + 1) * HIDDEN]);
    }
}
extern "C" {
    fn tela_image_modulation(
        target: *const f32,
        reference: *const f32,
        weight: *const std::ffi::c_void,
        bias: *const std::ffi::c_void,
        lut: *const f32,
        sh1: *mut f32,
        sc1: *mut f32,
        gate1: *mut f32,
        sh2: *mut f32,
        sc2: *mut f32,
        gate2: *mut f32,
    ) -> i32;
}
impl BlockModulation {
    pub(crate) fn project_image(
        &mut self,
        step: &tela_core::image_model::ImageStep,
        w: &DeviceBuffer,
        b: &DeviceBuffer,
        lut: &DeviceBuffer,
    ) -> Result<(), String> {
        if w.bytes != 2 * STRIDE * 8 * 2
            || b.bytes != 2 * STRIDE * 2
            || lut.bytes != 65536 * 4
            || self.shift1.bytes != 4 * HIDDEN * 4
        {
            return Err("invalid image modulation payload".into());
        }
        let rc = unsafe {
            tela_image_modulation(
                step.curve.as_ptr(),
                step.reference
                    .as_ref()
                    .map_or(std::ptr::null(), |r| r.as_ptr()),
                w.ptr,
                b.ptr,
                lut.ptr.cast(),
                self.shift1.ptr.cast(),
                self.scale1.ptr.cast(),
                self.gate1.ptr.cast(),
                self.shift2.ptr.cast(),
                self.scale2.ptr.cast(),
                self.gate2.ptr.cast(),
            )
        };
        if rc != 0 {
            return Err(crate::hip_error(rc));
        }
        Ok(())
    }
    #[cfg(test)]
    pub(crate) fn assert_same_image(&self, other: &Self, pinned: bool) -> Result<(), String> {
        let mut a = vec![0u32; HIDDEN];
        let mut b = vec![0u32; HIDDEN];
        let slots = if pinned { &[0, 1, 3][..] } else { &[0, 1][..] };
        let pairs = [
            (&self.shift1, &other.shift1),
            (&self.scale1, &other.scale1),
            (&self.gate1, &other.gate1),
            (&self.shift2, &other.shift2),
            (&self.scale2, &other.scale2),
            (&self.gate2, &other.gate2),
        ];
        for (part, (x, y)) in pairs.into_iter().enumerate() {
            for &slot in slots {
                x.download_at(slot * HIDDEN * 4, &mut a)?;
                y.download_at(slot * HIDDEN * 4, &mut b)?;
                if a != b {
                    return Err(format!("image modulation part {part} slot {slot} differs"));
                }
            }
        }
        Ok(())
    }
    pub fn new(table: &[f32]) -> Result<Self, String> {
        let n = slot_size(table)?;
        let allocate = || DeviceBuffer::new(n * size_of::<f32>());
        let mut result = Self {
            staging: vec![0.; n],
            shift1: allocate()?,
            scale1: allocate()?,
            gate1: allocate()?,
            shift2: allocate()?,
            scale2: allocate()?,
            gate2: allocate()?,
        };
        result.write(table)?;
        Ok(result)
    }
    /// Upload all modalities. The host buffer may be reused after each
    /// synchronous H2D transfer. Video generates its vectors directly on GPU.
    pub fn write(&mut self, table: &[f32]) -> Result<(), String> {
        if slot_size(table)? != self.staging.len() {
            return Err("AdaLN modality count changed".into());
        }
        for (part, dst) in [
            &self.shift1,
            &self.scale1,
            &self.gate1,
            &self.shift2,
            &self.scale2,
            &self.gate2,
        ]
        .into_iter()
        .enumerate()
        {
            gather(table, part, &mut self.staging);
            dst.write_slice(0, &self.staging)?;
        }
        Ok(())
    }
}

/// Simulate the legacy shortcut only for profiling. The old state remained
/// unchanged on a first-element match, including consecutive collisions.
#[derive(Default)]
pub struct ModulationAudit {
    legacy: Vec<f32>,
    missed: usize,
}
impl ModulationAudit {
    pub fn observe(&mut self, table: &[f32]) {
        if !table.is_empty() && self.legacy.first() == table.first() {
            if bytemuck::cast_slice::<f32, u8>(table)
                != bytemuck::cast_slice::<f32, u8>(&self.legacy)
            {
                self.missed += 1;
            }
        } else {
            self.legacy.clear();
            self.legacy.extend_from_slice(table);
        }
    }
    pub fn collisions(&self) -> usize {
        self.missed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refresh_every_modality_even_with_equal_first_elements() {
        assert!(slot_size(&[]).is_err());
        assert!(slot_size(&[1.]).is_err());
        let mut audit = ModulationAudit::default();
        let mut table: Vec<_> = (0..4 * STRIDE).map(|i| i as f32).collect();
        audit.observe(&table);
        audit.observe(&table);
        assert_eq!(audit.collisions(), 0);
        table[4 * STRIDE - 1] = -7.;
        audit.observe(&table);
        audit.observe(&table);
        assert_eq!(audit.collisions(), 2);
        let mut dst = vec![0.; slot_size(&table).unwrap()];
        for part in 0..6 {
            gather(&table, part, &mut dst);
            for m in 0..4 {
                let i = m * STRIDE + part * HIDDEN;
                assert_eq!(dst[m * HIDDEN..(m + 1) * HIDDEN], table[i..i + HIDDEN]);
            }
        }
        assert_eq!(dst.last(), Some(&-7.));
        table[0] = 1.;
        audit.observe(&table);
        audit.observe(&table);
        assert_eq!(audit.collisions(), 2);
    }

    #[test]
    #[ignore = "requires idle gfx1100 and TELA_IMAGE_DIT, no image inputs"]
    fn image_adaln_six_steps() -> Result<(), Box<dyn std::error::Error>> {
        use crate::edit_gpu::OutputOps;
        use tela_core::{
            adaln::sample_curve,
            image_model::{pdd_sigma, OutputDevice},
            reference::VISUAL_TIME,
            MappedSafeTensors,
        };
        crate::select_device(0)?;
        let st = MappedSafeTensors::open(std::env::var("TELA_IMAGE_DIT")?)?;
        let grid = st.f32_any("adaln_t_table")?;
        let mut blocks = Vec::new();
        for i in 0..50 {
            let key = format!("blocks.{i}.adaln_proj.linear");
            blocks.push((
                st.f32_any(&format!("{key}.weight"))?,
                st.f32_any(&format!("{key}.bias"))?,
            ));
        }
        let mut audit = ModulationAudit::default();
        let mut actual: Option<BlockModulation> = None;
        let mut out = vec![0f32; 4 * HIDDEN];
        for step in 0..6 {
            let time = 1. - pdd_sigma(step);
            let curve = sample_curve(&grid, time);
            let clean = sample_curve(&grid, time.max(VISUAL_TIME));
            for (w, b) in &blocks {
                let mut table = OutputOps.project(&curve, w, b)?;
                table.extend(OutputOps.project(&clean, &w[..STRIDE * 8], &b[..STRIDE])?);
                audit.observe(&table);
                if let Some(m) = &mut actual {
                    m.write(&table)?;
                } else {
                    actual = Some(BlockModulation::new(&table)?);
                }
                let m = actual.as_ref().unwrap();
                for (part, buf) in [
                    &m.shift1, &m.scale1, &m.gate1, &m.shift2, &m.scale2, &m.gate2,
                ]
                .into_iter()
                .enumerate()
                {
                    buf.download(&mut out)?;
                    for (slot, v) in out.chunks_exact(HIDDEN).enumerate() {
                        let start = slot * STRIDE + part * HIDDEN;
                        assert!(v
                            .iter()
                            .zip(&table[start..])
                            .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()));
                    }
                }
            }
        }
        eprintln!(
            "image AdaLN slots=4 blocks=300 exact=true legacy_collisions={}",
            audit.collisions()
        );
        Ok(())
    }
}
