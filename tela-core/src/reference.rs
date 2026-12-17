//! Still-image references for MiniMax-H3. Keep text-tower (three-axis MRoPE)
//! positions separate from the joint DiT's sequence and spatial positions.
use crate::block::{SegmentKind, HIDDEN};
use crate::linear_bf16::LinearBf16;
use crate::model::{frame_grid, patchify};
use crate::norm::to_bf16;
use crate::text_encoder::TE_HIDDEN;
use std::sync::Arc;

pub const VISION_START: u32 = 151652;
pub const VISION_END: u32 = 151653;
pub const VISUAL_TIME: f32 = 0.999;

pub struct VisionSpan {
    pub start: usize,
    pub height: usize,
    pub width: usize,
    pub merged: Arc<Vec<f32>>,
    pub deep: [Arc<Vec<f32>>; 3],
}

#[derive(Default)]
pub struct VisionPrompt {
    pub ids: Vec<u32>,
    pub tags: Vec<i32>,
    pub positions: Vec<[usize; 3]>,
    pub spans: Vec<VisionSpan>,
    cursor: usize,
}
impl VisionPrompt {
    pub fn text(&mut self, ids: &[u32]) {
        for &id in ids {
            self.token(id, 1);
        }
    }
    fn token(&mut self, id: u32, tag: i32) {
        self.ids.push(id);
        self.tags.push(tag);
        self.positions.push([self.cursor; 3]);
        self.cursor += 1;
    }
    pub fn picture(
        &mut self,
        height: usize,
        width: usize,
        merged: Vec<f32>,
        deep: [Vec<f32>; 3],
    ) -> Result<(), String> {
        self.picture_shared(height, width, Arc::new(merged), deep.map(Arc::new))
    }
    pub fn picture_shared(
        &mut self,
        height: usize,
        width: usize,
        merged: Arc<Vec<f32>>,
        deep: [Arc<Vec<f32>>; 3],
    ) -> Result<(), String> {
        let count = height
            .checked_mul(width)
            .filter(|n| *n > 0 && *n <= 4096)
            .ok_or("invalid vision grid")?;
        if merged.len() != count * TE_HIDDEN || deep.iter().any(|v| v.len() != merged.len()) {
            return Err("bad Qwen vision feature shape".into());
        }
        self.token(VISION_START, 0);
        self.spans.push(VisionSpan {
            start: self.ids.len(),
            height,
            width,
            merged,
            deep,
        });
        for y in 0..height {
            for x in 0..width {
                self.ids.push(0); // Placeholder overwritten by the vision merger before layer 0.
                self.tags.push(0);
                self.positions
                    .push([self.cursor, self.cursor + y, self.cursor + x]);
            }
        }
        self.cursor += height.max(width);
        self.token(VISION_END, 0);
        Ok(())
    }
    pub fn embed(&self, x: &mut [f32]) {
        assert_eq!(x.len(), self.ids.len() * TE_HIDDEN);
        for span in &self.spans {
            let base = span.start * TE_HIDDEN;
            x[base..base + span.merged.len()].copy_from_slice(&span.merged);
        }
    }
    pub fn inject(&self, layer: usize, x: &mut [f32]) {
        if layer >= 3 {
            return;
        }
        for span in &self.spans {
            let base = span.start * TE_HIDDEN;
            for (a, b) in x[base..base + span.merged.len()]
                .iter_mut()
                .zip(span.deep[layer].iter())
            {
                *a = to_bf16(*a + to_bf16(*b));
            }
        }
    }
    pub fn coordinate(&self, row: usize, pair: usize) -> usize {
        // Qwen3-VL interleaves (24,20,20) pairs. The last four are temporal.
        self.positions[row][if pair < 60 { pair % 3 } else { 0 }]
    }
}

pub struct RefLatent {
    pub height: usize,
    pub width: usize,
    /// Channel-major normalized VAE latent after visual condition augmentation.
    pub values: Vec<f32>,
}

/// The reference patch embeddings are fixed for the full denoising trajectory.
pub struct ImageLayout {
    pub positions: Vec<[f32; 3]>,
    pub mod_index: Vec<i32>,
    pub segments: Vec<(usize, SegmentKind)>,
    pub context: Vec<f32>,
    pub target_start: usize,
    pub pin_target: bool,
}
impl ImageLayout {
    pub fn new(
        tags: &[i32],
        refs: &[RefLatent],
        h: usize,
        w: usize,
        proj: &LinearBf16,
    ) -> Result<Self, String> {
        if tags.iter().any(|&v| v != 0 && v != 1) {
            return Err("invalid text modality".into());
        }
        let mut positions: Vec<_> = (0..tags.len()).map(|i| [i as f32, 0., 0.]).collect();
        let mut mod_index = tags.to_vec();
        let mut context = Vec::new();
        for (idx, r) in refs.iter().enumerate() {
            if r.height == 0
                || r.width == 0
                || r.height % 2 != 0
                || r.width % 2 != 0
                || r.height
                    .checked_mul(r.width)
                    .and_then(|n| n.checked_mul(24))
                    != Some(r.values.len())
            {
                return Err(format!("invalid reference {} latent dimensions", idx + 1));
            }
            let patches = patchify(&r.values, r.height, r.width);
            let n = r.height * r.width / 4;
            let projected = proj.forward(&patches, n);
            if projected.len() != n * HIDDEN {
                return Err("invalid reference projection".into());
            }
            context.extend(projected.into_iter().map(to_bf16));
            append_grid(&mut positions, tags.len() + idx, r.height, r.width);
            // Second time slot, video modality (1*3+0). The target uses slot 0.
            mod_index.resize(positions.len(), 3);
        }
        let target_start = positions.len();
        append_grid(&mut positions, tags.len() + refs.len(), h, w);
        mod_index.resize(positions.len(), 0);
        let segments = mod_index
            .iter()
            .map(|&tag| match tag {
                3 => (1, SegmentKind::Video),
                1 => (0, SegmentKind::Text),
                _ => (0, SegmentKind::Video),
            })
            .collect();
        Ok(Self {
            positions,
            mod_index,
            segments,
            context,
            target_start,
            pin_target: false,
        })
    }
}
fn append_grid(pos: &mut Vec<[f32; 3]>, time: usize, h: usize, w: usize) {
    let (ys, xs) = frame_grid(h, w);
    for y in ys {
        for &x in &xs {
            pos.push([time as f32, y as f32, x as f32]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interleaved_vision_positions_and_tags() {
        let mut p = VisionPrompt::default();
        p.text(&[42]);
        p.picture(
            2,
            3,
            vec![1.; 6 * TE_HIDDEN],
            std::array::from_fn(|i| vec![(i + 1) as f32; 6 * TE_HIDDEN]),
        )
        .unwrap();
        p.text(&[7]);
        assert_eq!(p.positions[7], [2, 3, 4]);
        assert_eq!(p.coordinate(7, 59), 4);
        assert_eq!(p.coordinate(7, 61), 2);
        assert_eq!(p.positions[9], [6; 3]);
        assert_eq!(p.tags, [1, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        let mut x = vec![0.; p.ids.len() * TE_HIDDEN];
        p.embed(&mut x);
        p.inject(1, &mut x);
        assert_eq!(x[TE_HIDDEN], 0.);
        assert_eq!(x[2 * TE_HIDDEN], 3.);
        assert_eq!(x[8 * TE_HIDDEN], 0.);
    }
    #[test]
    fn reference_order_and_target_time() {
        let mut w = vec![0.; 96 * HIDDEN];
        w[0] = 1.;
        let proj = LinearBf16::new(w, None, HIDDEN, 96);
        let a = RefLatent {
            height: 2,
            width: 4,
            values: vec![1.; 24 * 8],
        };
        let b = RefLatent {
            height: 2,
            width: 2,
            values: vec![2.; 24 * 4],
        };
        let layout = ImageLayout::new(&[1, 0], &[a, b], 4, 2, &proj).unwrap();
        assert_eq!(layout.target_start, 5);
        assert_eq!(layout.mod_index, [1, 0, 3, 3, 3, 0, 0]);
        assert_eq!(
            layout
                .positions
                .iter()
                .map(|p| p[0] as usize)
                .collect::<Vec<_>>(),
            [0, 1, 2, 2, 3, 4, 4]
        );
        assert_eq!(layout.context[0], 1.);
        assert_eq!(layout.context[2 * HIDDEN], 2.);
        let simple = ImageLayout::new(&[1, 1], &[], 4, 2, &proj).unwrap();
        assert_eq!(simple.positions, crate::model::pack_positions(2, 4, 2));
    }
}
