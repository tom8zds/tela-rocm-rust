//! H3 image conditions for video. Physical order is prefix, target audio,
//! target video, fixed patches. Their time coordinates depend on the workflow.
use crate::{
    model::{frame_grid, patchify_video},
    refmod,
    remake::VISUAL_AUG,
    video::{latent_start, noise, Geometry},
    video_encoder::Clip,
};

pub const MAX_SHEETS: usize = 9;
pub const MAX_PREFIX: usize = 1536;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameRole {
    First,
    Last,
    Sheet,
    Guide,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Picture {
    pub role: FrameRole,
    pub clip: Clip,
}
/// A visual RefMod latent rendered as extra reference rows. The latent is
/// channel-first `[24, T, H, W]` (H/W are latent sizes, even) as stored in a
/// RefMod safetensors file.
#[derive(Clone, Debug)]
pub struct RefModVisual {
    pub kind: refmod::Kind,
    pub t: usize,
    pub h: usize,
    pub w: usize,
    pub latent: Vec<f32>,
}
impl RefModVisual {
    pub fn checked(
        kind: refmod::Kind,
        t: usize,
        h: usize,
        w: usize,
        latent: Vec<f32>,
    ) -> Result<Self, String> {
        if kind == refmod::Kind::Audio {
            return Err("audio RefMods are not supported in video generation".into());
        }
        if t < 1 || h == 0 || w == 0 {
            return Err("invalid RefMod latent dimensions".into());
        }
        if kind == refmod::Kind::Image && t != 1 {
            return Err("invalid RefMod image latent frames".into());
        }
        if h % 2 != 0 || w % 2 != 0 {
            return Err("invalid RefMod latent dimensions".into());
        }
        let expected = crate::refmod::LATENT_CHANNELS
            .checked_mul(t)
            .and_then(|n| n.checked_mul(h))
            .and_then(|n| n.checked_mul(w));
        if expected != Some(latent.len()) {
            return Err("invalid RefMod latent dimensions".into());
        }
        if latent.iter().any(|v| !v.is_finite()) {
            return Err("invalid RefMod latent values".into());
        }
        Ok(Self {
            kind,
            t,
            h,
            w,
            latent,
        })
    }
    pub fn rows(&self) -> usize {
        self.t * (self.h / 2) * (self.w / 2)
    }
    fn time_span(&self) -> f64 {
        if self.kind == refmod::Kind::Image {
            1.0
        } else {
            latent_start(self.t) as f64 * (5.0 / 3.0)
        }
    }
}

#[derive(Clone, Debug)]
pub struct Pictures {
    grid: Geometry,
    frames: usize,
    inputs: Vec<Picture>,
    refmods: Vec<RefModVisual>,
    rows: usize,
}
impl Pictures {
    pub fn new(grid: Geometry, frames: usize, inputs: Vec<Picture>) -> Result<Self, String> {
        Self::new_with_refmods(grid, frames, inputs, Vec::new())
    }
    pub fn new_with_refmods(
        grid: Geometry,
        frames: usize,
        inputs: Vec<Picture>,
        refmods: Vec<RefModVisual>,
    ) -> Result<Self, String> {
        let g = Geometry::new(grid.width, grid.height, frames)?;
        if (g.frames, g.video_rows, g.audio_ticks, g.latent_frames)
            != (
                grid.frames,
                grid.video_rows,
                grid.audio_ticks,
                grid.latent_frames,
            )
            || g.width.min(g.height) < 64
            || g.width.max(g.height) > 4096
            || g.target_rows() > 65023
        {
            return Err("invalid conditioned video grid".into());
        }
        use FrameRole::*;
        let roles: Vec<_> = inputs.iter().map(|p| p.role).collect();
        let keys = matches!(&roles[..], [First] | [Last] | [First, Last]);
        if keys && frames < 5 {
            return Err("keyframes require at least 5 output frames".into());
        }
        // Physical order follows H3 layout regroup: guide then picture rows.
        // The prompt and rotary timeline still place the pictures first.
        let guides = usize::from(roles.first() == Some(&Guide));
        if !keys
            && ((roles.is_empty() && refmods.is_empty())
                || roles.len() - guides > MAX_SHEETS
                || roles[guides..].iter().any(|r| *r != Sheet))
        {
            return Err(
                "use FL2VA keyframes or Ref2VA with up to one guide and nine pictures".into(),
            );
        }
        let mut rows = 0;
        for pic in &inputs {
            let count = pic.clip.frames();
            if pic.role == Guide {
                if count < 5 || (count - 5) % 17 != 0 || count > g.frames {
                    return Err("guide must fit the internal 5+17n frame grid".into());
                }
            } else if count != 1 || (keys && pic.clip.size() != (grid.width, grid.height)) {
                return Err("invalid visual condition dimensions".into());
            }
            rows += pic.clip.rows();
        }
        for rm in &refmods {
            if rm.kind == refmod::Kind::Audio {
                return Err("audio RefMods are not supported in video generation".into());
            }
            if rm.t < 1 || rm.h == 0 || rm.w == 0 {
                return Err("invalid RefMod latent dimensions".into());
            }
            if rm.kind == refmod::Kind::Image && rm.t != 1 {
                return Err("invalid RefMod image latent frames".into());
            }
            if rm.h % 2 != 0 || rm.w % 2 != 0 {
                return Err("invalid RefMod latent dimensions".into());
            }
            let expected = refmod::LATENT_CHANNELS
                .checked_mul(rm.t)
                .and_then(|n| n.checked_mul(rm.h))
                .and_then(|n| n.checked_mul(rm.w));
            if expected != Some(rm.latent.len()) || rm.latent.iter().any(|v| !v.is_finite()) {
                return Err("invalid RefMod latent dimensions".into());
            }
            rows = rows
                .checked_add(rm.rows())
                .ok_or("visual conditions exceed joint video capacity")?;
        }
        if g.target_rows().saturating_add(rows) >= 65535 {
            return Err("visual conditions exceed joint video capacity".into());
        }
        Ok(Self {
            grid,
            frames,
            inputs,
            refmods,
            rows,
        })
    }
    pub fn target(&self) -> Geometry {
        self.grid
    }
    pub fn inputs(&self) -> &[Picture] {
        &self.inputs
    }
    pub fn refmods(&self) -> &[RefModVisual] {
        &self.refmods
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn joint_rows(&self, prefix: usize) -> Result<usize, String> {
        if !(1..=MAX_PREFIX).contains(&prefix) {
            return Err("expected 1..1536 video text and vision tokens".into());
        }
        let total = prefix + self.grid.target_rows() + self.rows;
        if total > 65535 {
            return Err(format!("video needs {total} joint rows, limit 65535"));
        }
        Ok(total)
    }
    pub fn layout(&self, tags: &[i32]) -> Result<(Vec<i32>, Vec<[f32; 3]>), String> {
        let n = self.joint_rows(tags.len())?;
        if tags.iter().any(|&v| !matches!(v, 0 | 1)) {
            return Err("invalid video prompt tag".into());
        }
        let mut slots = tags.to_vec();
        slots.resize(tags.len() + self.grid.audio_ticks * 2, 2);
        slots.resize(tags.len() + self.grid.target_rows(), 0);
        slots.resize(n, 3);
        let origin = tags.len() as f64;
        let guide_index = self.inputs.iter().position(|p| p.role == FrameRole::Guide);
        let guide = guide_index.map(|i| &self.inputs[i]);
        let sheet_count = self
            .inputs
            .iter()
            .filter(|p| p.role == FrameRole::Sheet)
            .count();
        let guide_origin = origin + sheet_count as f64;
        let refmod_cursor = guide_origin + guide.map_or(0., |p| p.clip.frames() as f64 * (5. / 3.));
        let mut refmod_start = Vec::with_capacity(self.refmods.len());
        let mut cursor = refmod_cursor;
        for rm in &self.refmods {
            refmod_start.push(cursor);
            cursor += rm.time_span();
        }
        let target = cursor;
        let mut positions = Vec::with_capacity(n);
        positions.extend((0..tags.len()).map(|i| [i as f32, 0., 0.]));
        positions.extend(self.grid.positions(target));
        fn push_picture(positions: &mut Vec<[f32; 3]>, p: &Picture, t: f64) {
            let (w, h) = p.clip.size();
            let (y, x) = frame_grid(h / 16, w / 16);
            for frame in 0..p.clip.latent_frames() {
                let time = t + latent_start(frame) as f64 * (5. / 3.);
                for &yy in &y {
                    for &xx in &x {
                        positions.push([time as f32, yy as f32, xx as f32]);
                    }
                }
            }
        }
        // Physical order mirrors reference regroup: keyframes (cond), raw
        // guide, video RefMods (t>1), raw sheets, image RefMods (t==1).
        for p in self
            .inputs
            .iter()
            .filter(|p| matches!(p.role, FrameRole::First | FrameRole::Last))
        {
            let t = match p.role {
                FrameRole::First => target,
                // The decoder crops padding at the end. Condition the last
                // delivered frame even when the internal sample is longer.
                FrameRole::Last => target + (self.frames - 1) as f64 * (5. / 3.),
                _ => unreachable!(),
            };
            push_picture(&mut positions, p, t);
        }
        if let Some(i) = guide_index {
            push_picture(&mut positions, &self.inputs[i], guide_origin);
        }
        fn push_refmod(positions: &mut Vec<[f32; 3]>, rm: &RefModVisual, start: f64) {
            let (y, x) = frame_grid(rm.h, rm.w);
            for frame in 0..rm.t {
                let time = start + latent_start(frame) as f64 * (5. / 3.);
                for &yy in &y {
                    for &xx in &x {
                        positions.push([time as f32, yy as f32, xx as f32]);
                    }
                }
            }
        }
        for (i, rm) in self.refmods.iter().enumerate() {
            if rm.t > 1 {
                push_refmod(&mut positions, rm, refmod_start[i]);
            }
        }
        let mut sheet_ordinal = 0usize;
        for p in self.inputs.iter().filter(|p| p.role == FrameRole::Sheet) {
            push_picture(&mut positions, p, origin + sheet_ordinal as f64);
            sheet_ordinal += 1;
        }
        for (i, rm) in self.refmods.iter().enumerate() {
            if rm.t <= 1 {
                push_refmod(&mut positions, rm, refmod_start[i]);
            }
        }
        debug_assert_eq!(positions.len(), n);
        Ok((slots, positions))
    }
    pub fn condition(self, inputs: Vec<Vec<f32>>, seed: u64) -> Result<EncodedPictures, String> {
        if inputs.len() != self.inputs.len() {
            return Err("incorrect number of video conditions".into());
        }
        let augment = |data: Vec<f32>| -> Vec<f32> {
            let random = noise(data.len(), 2, seed);
            data.iter()
                .zip(random)
                .map(|(v, n)| VISUAL_AUG * v + (1. - VISUAL_AUG) * n)
                .collect()
        };
        let mut raw_aug = Vec::with_capacity(inputs.len());
        for (p, data) in self.inputs.iter().zip(&inputs) {
            if data.len() != p.clip.rows() * 96 || data.iter().any(|x| !x.is_finite()) {
                return Err("invalid video VAE reference patches".into());
            }
            raw_aug.push(augment(data.clone()));
        }
        let mut rm_aug = Vec::with_capacity(self.refmods.len());
        for rm in &self.refmods {
            let rows = patchify_video(&rm.latent, rm.t, rm.h, rm.w);
            if rows.len() != rm.rows() * 96 || rows.iter().any(|x| !x.is_finite()) {
                return Err("invalid RefMod latent values".into());
            }
            rm_aug.push(augment(rows));
        }
        let mut patches = Vec::with_capacity(self.rows * 96);
        let push_raw = |i: usize, patches: &mut Vec<f32>| {
            patches.extend_from_slice(&raw_aug[i]);
        };
        let push_rm = |i: usize, patches: &mut Vec<f32>| {
            patches.extend_from_slice(&rm_aug[i]);
        };
        for (i, p) in self.inputs.iter().enumerate() {
            if matches!(p.role, FrameRole::First | FrameRole::Last) {
                push_raw(i, &mut patches);
            }
        }
        let guide_index = self.inputs.iter().position(|p| p.role == FrameRole::Guide);
        if let Some(i) = guide_index {
            push_raw(i, &mut patches);
        }
        for (i, rm) in self.refmods.iter().enumerate() {
            if rm.t > 1 {
                push_rm(i, &mut patches);
            }
        }
        for (i, p) in self.inputs.iter().enumerate() {
            if p.role == FrameRole::Sheet {
                push_raw(i, &mut patches);
            }
        }
        for (i, rm) in self.refmods.iter().enumerate() {
            if rm.t <= 1 {
                push_rm(i, &mut patches);
            }
        }
        if patches.len() != self.rows * 96 {
            return Err("video condition row count mismatch".into());
        }
        Ok(EncodedPictures {
            plan: self,
            patches,
            latents: inputs,
        })
    }
}
impl Picture {
    pub fn reference(w: usize, h: usize, area: f64) -> Result<Self, String> {
        if w == 0 || h == 0 || !area.is_finite() || area <= 0. {
            return Err("invalid video reference area".into());
        }
        let ratio = (area / (w as f64 * h as f64)).sqrt().min(1.);
        let side = |n: usize| ((n as f64 * ratio / 32.).round_ties_even().max(1.) * 32.) as usize;
        Ok(Self {
            role: FrameRole::Sheet,
            clip: Clip::new(side(w), side(h), 1)?,
        })
    }
}
pub struct EncodedPictures {
    plan: Pictures,
    patches: Vec<f32>,
    /// Raw unaugmented VAE latents, retained so a two-stage latent upscale
    /// can repack the same references with the stage-2 seed.
    latents: Vec<Vec<f32>>,
}
impl EncodedPictures {
    pub fn plan(&self) -> &Pictures {
        &self.plan
    }
    pub fn patches(&self) -> &[f32] {
        &self.patches
    }
    pub fn raw_latents(&self) -> &[Vec<f32>] {
        &self.latents
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use FrameRole::*;
    fn pic(role: FrameRole) -> Picture {
        Picture {
            role,
            clip: Clip::new(96, 64, 1).unwrap(),
        }
    }
    #[test]
    fn keyframes_have_output_time_and_separate_slots() {
        for frames in [5, 22, 24, 39, 120] {
            let g = Geometry::new(96, 64, frames).unwrap();
            let p = Pictures::new(g, frames, vec![pic(First), pic(Last)]).unwrap();
            let (slots, pos) = p.layout(&[1, 0, 1]).unwrap();
            let start = 3 + g.target_rows();
            assert_eq!(slots[..3], [1, 0, 1]);
            assert!(slots[3..3 + 2 * g.audio_ticks].iter().all(|&s| s == 2));
            assert!(slots[3 + 2 * g.audio_ticks..start].iter().all(|&s| s == 0));
            assert_eq!(slots[start..], [3; 12]);
            assert_eq!(
                &pos[start..start + 6],
                &pos[3 + 2 * g.audio_ticks..3 + 2 * g.audio_ticks + 6]
            );
            assert_eq!(
                pos[start + 6][0],
                (3. + (frames - 1) as f64 * (5. / 3.)) as f32
            );
            assert_eq!(p.layout(&[1, 1, 1, 1, 1]).unwrap().1[start + 2][0], 5.);
        }
    }
    #[test]
    fn sheets_are_ordered_and_augmentation_is_per_picture() {
        let g = Geometry::new(96, 64, 22).unwrap();
        let plan = || Pictures::new(g, 22, vec![pic(Sheet), pic(Sheet)]).unwrap();
        let (_, pos) = plan().layout(&[1, 0]).unwrap();
        assert_eq!(pos[2][0], 4.);
        assert_eq!(pos[2 + g.target_rows()][0], 2.);
        assert_eq!(pos[8 + g.target_rows()][0], 3.);
        let input = vec![vec![1.; 576], vec![1.; 576]];
        let c = plan().condition(input.clone(), 3).unwrap();
        assert_eq!(&c.patches()[..576], &c.patches()[576..]);
        assert_ne!(c.patches(), plan().condition(input, 5).unwrap().patches());
        assert!(plan().condition(vec![], 0).is_err());
        assert!(plan()
            .condition(vec![vec![0.; 576], vec![f32::NAN; 576]], 0)
            .is_err());
        assert_eq!(
            Picture::reference(1024, 512, 128. * 64.)
                .unwrap()
                .clip
                .size(),
            (128, 64)
        );
        assert_eq!(
            Picture::reference(64, 96, 1024. * 1024.)
                .unwrap()
                .clip
                .size(),
            (64, 96)
        );
    }
    #[test]
    fn guide_is_before_sheets_in_memory_and_after_in_time() {
        let g = Geometry::new(96, 64, 24).unwrap();
        let video = Picture {
            role: Guide,
            clip: Clip::new(64, 64, 22).unwrap(),
        };
        let plan = Pictures::new(g, 24, vec![video, pic(Sheet), pic(Sheet)]).unwrap();
        let (slots, pos) = plan.layout(&[1, 1, 0]).unwrap();
        let first = 3 + g.target_rows();
        assert_eq!(plan.rows(), 28 + 12);
        assert_eq!(pos[first][0], 5.);
        assert_eq!(pos[first + 20][0], (5. + 17. * 5. / 3.) as f32);
        assert_eq!(pos[first + 28][0], 3.);
        assert_eq!(pos[first + 34][0], 4.);
        assert_eq!(pos[3][0], (5. + 22. * 5. / 3.) as f32);
        assert!(slots[first..].iter().all(|&slot| slot == 3));
        assert!(Pictures::new(g, 24, vec![pic(Sheet), video]).is_err());
        assert!(Pictures::new(g, 24, vec![video, video]).is_err());
        assert!(Pictures::new(g, 24, vec![pic(Guide)]).is_err());
    }
    #[test]
    fn invalid_mixes_and_capacity_fail_before_encoding() {
        let g = Geometry::new(96, 64, 24).unwrap();
        for roles in [
            vec![],
            vec![First, Sheet],
            vec![Last, First],
            vec![First, First],
            vec![Sheet; 10],
        ] {
            assert!(Pictures::new(g, 24, roles.into_iter().map(pic).collect()).is_err());
        }
        let p = Pictures::new(g, 24, vec![pic(Last)]).unwrap();
        assert!(p.layout(&[2]).is_err());
        assert!(p.joint_rows(1537).is_err());
        let big = Geometry::new(4096, 4096, 5).unwrap();
        let key = |role| Picture {
            role,
            clip: Clip::new(4096, 4096, 1).unwrap(),
        };
        assert!(Pictures::new(big, 5, vec![key(First), key(Last)]).is_err());
    }
    fn rmod(kind: refmod::Kind, t: usize, h: usize, w: usize, base: f32) -> RefModVisual {
        let latent = (0..24 * t * h * w)
            .map(|i| base + i as f32 * 0.01)
            .collect();
        RefModVisual {
            kind,
            t,
            h,
            w,
            latent,
        }
    }

    #[test]
    fn refmod_only_image_layout_and_augmentation() {
        use crate::model::patchify_video;
        let g = Geometry::new(96, 64, 22).unwrap();
        let image = rmod(refmod::Kind::Image, 1, 4, 6, -1.0);
        let rows = image.rows();
        assert_eq!(rows, 6);
        let plan = Pictures::new_with_refmods(g, 22, vec![], vec![image.clone()]).unwrap();
        assert_eq!(plan.rows(), rows);
        assert_eq!(plan.refmods().len(), 1);
        let (slots, pos) = plan.layout(&[1, 0]).unwrap();
        assert_eq!(pos.len(), 2 + g.target_rows() + rows);
        assert_eq!(slots[..2], [1, 0]);
        assert!(slots[2..2 + 2 * g.audio_ticks].iter().all(|&s| s == 2));
        assert!(slots[2 + 2 * g.audio_ticks..2 + g.target_rows()]
            .iter()
            .all(|&s| s == 0));
        assert!(slots[2 + g.target_rows()..].iter().all(|&s| s == 3));
        // Image RefMod starts after text (no raw refs/guides) and spans one.
        let target = 3.0f64;
        assert_eq!(pos[2][0], target as f32);
        assert_eq!(pos[2 + 2 * g.audio_ticks][0], target as f32);
        let ref_rows = &pos[2 + g.target_rows()..];
        assert_eq!(pos[2][0], 3.0);
        assert!(ref_rows.iter().all(|p| p[0] == 2.0f32));
        let encoded = plan.clone().condition(vec![], 7).unwrap();
        assert!(encoded.raw_latents().is_empty());
        let expected_patch = patchify_video(&image.latent, 1, 4, 6);
        assert_eq!(expected_patch.len(), rows * 96);
        let random = noise(expected_patch.len(), 2, 7);
        for (i, (&v, &n)) in expected_patch.iter().zip(&random).enumerate() {
            let want = VISUAL_AUG * v + (1. - VISUAL_AUG) * n;
            assert!((encoded.patches()[i] - want).abs() < 1e-6);
        }
        // Wrong input count still errors.
        assert!(plan.condition(vec![vec![0.; 96]], 7).is_err());
    }

    #[test]
    fn refmod_video_and_image_order_time_and_copies() {
        use crate::model::patchify_video;
        let g = Geometry::new(96, 64, 22).unwrap();
        let img_a = rmod(refmod::Kind::Image, 1, 2, 2, 1.0);
        let vid_b = rmod(refmod::Kind::Video, 2, 4, 4, 2.0);
        let img_c = rmod(refmod::Kind::Image, 1, 2, 2, 3.0);
        assert_eq!(vid_b.rows(), 8);
        let refmods = vec![img_a.clone(), vid_b.clone(), img_c.clone()];
        let plan = Pictures::new_with_refmods(g, 22, vec![], refmods.clone()).unwrap();
        assert_eq!(plan.rows(), 1 + 8 + 1);
        let (_, pos) = plan.layout(&[1]).unwrap();
        let origin = 1.0f64;
        let span_vid = 5.0f64 * 5.0 / 3.0;
        let start_a = origin;
        let start_b = start_a + 1.0;
        let start_c = start_b + span_vid;
        let target = start_c + 1.0;
        // Target positions use the post-RefMod timeline.
        assert_eq!(pos[1][0], target as f32);
        let base = 1 + g.target_rows();
        // Physical order: video (t>1), then images (t==1) in original order.
        let video_pos = &pos[base..base + 8];
        let (y, x) = frame_grid(4, 4);
        let per_frame = y.len() * x.len();
        assert_eq!(per_frame, 4);
        for (i, p) in video_pos.iter().enumerate() {
            let frame = i / per_frame;
            let time = start_b + latent_start(frame) as f64 * (5. / 3.);
            assert!((p[0] - time as f32).abs() < 1e-4, "i={i}");
        }
        assert_eq!(pos[base + 8][0], start_a as f32);
        assert_eq!(pos[base + 9][0], start_c as f32);
        // Condition patches mirror physical order and per-block augmentation.
        let encoded = plan.clone().condition(vec![], 11).unwrap();
        let blocks = [
            (patchify_video(&vid_b.latent, 2, 4, 4), 8 * 96usize),
            (patchify_video(&img_a.latent, 1, 2, 2), 1 * 96),
            (patchify_video(&img_c.latent, 1, 2, 2), 1 * 96),
        ];
        let mut offset = 0usize;
        for (rows, len) in blocks {
            assert_eq!(rows.len(), len);
            let random = noise(len, 2, 11);
            for j in 0..len {
                let want = VISUAL_AUG * rows[j] + (1. - VISUAL_AUG) * random[j];
                assert!(
                    (encoded.patches()[offset + j] - want).abs() < 1e-6,
                    "offset={offset} j={j}"
                );
            }
            offset += len;
        }
        assert_eq!(offset, encoded.patches().len());
        // Different seed changes only the augmentation noise.
        let other = plan.clone().condition(vec![], 12).unwrap();
        assert_ne!(encoded.patches(), other.patches());
    }

    #[test]
    fn raw_guide_sheets_and_refmods_keep_reference_physical_order_and_time() {
        use crate::model::patchify_video;
        let g = Geometry::new(96, 64, 22).unwrap();
        let guide = Picture {
            role: Guide,
            clip: Clip::new(64, 64, 22).unwrap(),
        };
        let sheet = pic(Sheet);
        let video_rm = rmod(refmod::Kind::Video, 2, 4, 4, 4.0);
        let image_rm = rmod(refmod::Kind::Image, 1, 2, 2, 5.0);
        let plan = Pictures::new_with_refmods(
            g,
            22,
            vec![guide, sheet],
            vec![video_rm.clone(), image_rm.clone()],
        )
        .unwrap();
        let guide_rows = guide.clip.rows();
        let sheet_rows = sheet.clip.rows();
        assert_eq!(
            plan.rows(),
            guide_rows + video_rm.rows() + sheet_rows + image_rm.rows()
        );
        let (_, pos) = plan.layout(&[1, 0]).unwrap();
        let origin = 2.0f64;
        let sheet_count = 1.0;
        let guide_origin = origin + sheet_count;
        let guide_span = 22.0f64 * 5.0 / 3.0;
        let ref_cursor = guide_origin + guide_span;
        let rm_span = 5.0f64 * 5.0 / 3.0;
        let image_start = ref_cursor + rm_span;
        let target = image_start + 1.0;
        assert!((pos[2][0] - target as f32).abs() < 1e-4);
        let base = 2 + g.target_rows();
        // guide group: raw guide, then video refmod.
        let mut at = base;
        assert!((pos[at][0] - guide_origin as f32).abs() < 1e-4);
        at += guide_rows;
        assert!((pos[at][0] - ref_cursor as f32).abs() < 1e-4);
        at += video_rm.rows();
        // sheet group: raw sheet, then image refmod.
        assert_eq!(pos[at][0], origin as f32);
        at += sheet_rows;
        assert!((pos[at][0] - image_start as f32).abs() < 1e-4);
        at += image_rm.rows();
        assert_eq!(at, pos.len());

        let raw_guide = vec![0.25f32; guide_rows * 96];
        let raw_sheet = vec![0.5f32; sheet_rows * 96];
        let encoded = plan
            .condition(vec![raw_guide.clone(), raw_sheet.clone()], 5)
            .unwrap();
        // Physical order in patches: guide, video refmod, sheet, image refmod.
        let guide_len = guide_rows * 96;
        let video_len = video_rm.rows() * 96;
        let sheet_len = sheet_rows * 96;
        let image_len = image_rm.rows() * 96;
        assert_eq!(
            encoded.patches().len(),
            guide_len + video_len + sheet_len + image_len
        );
        let expected_block = |src: &[f32], out: &[f32]| {
            let random = noise(src.len(), 2, 5);
            for i in 0..src.len() {
                let want = VISUAL_AUG * src[i] + (1. - VISUAL_AUG) * random[i];
                assert!((out[i] - want).abs() < 1e-6);
            }
        };
        expected_block(&raw_guide, &encoded.patches()[..guide_len]);
        expected_block(
            &patchify_video(&video_rm.latent, 2, 4, 4),
            &encoded.patches()[guide_len..guide_len + video_len],
        );
        expected_block(
            &raw_sheet,
            &encoded.patches()[guide_len + video_len..guide_len + video_len + sheet_len],
        );
        expected_block(
            &patchify_video(&image_rm.latent, 1, 2, 2),
            &encoded.patches()[guide_len + video_len + sheet_len..],
        );
        assert_eq!(encoded.raw_latents().len(), 2);
    }

    #[test]
    fn raw_sheets_plus_image_refmod_and_keyframes_plus_refmod() {
        let g = Geometry::new(96, 64, 22).unwrap();
        let sheet1 = pic(Sheet);
        let sheet2 = pic(Sheet);
        let image_rm = rmod(refmod::Kind::Image, 1, 2, 2, 9.0);
        let plan = Pictures::new_with_refmods(g, 22, vec![sheet1, sheet2], vec![image_rm.clone()])
            .unwrap();
        let (_, pos) = plan.layout(&[1]).unwrap();
        let base = 1 + g.target_rows();
        // sheets are at origin+0, origin+1; refmod image follows after guide span.
        assert_eq!(pos[base][0], 1.0);
        assert_eq!(pos[base + sheet1.clip.rows()][0], 2.0);
        let image_pos = base + sheet1.clip.rows() + sheet2.clip.rows();
        assert_eq!(pos[image_pos][0], 3.0);
        assert_eq!(pos[1][0], 4.0); // target after the 1-unit image RefMod

        // Keyframes and RefMods coexist: target is shifted after the block.
        let g = Geometry::new(96, 64, 24).unwrap();
        let kf_first = pic(First);
        let kf_last = pic(Last);
        let plan =
            Pictures::new_with_refmods(g, 24, vec![kf_first, kf_last], vec![image_rm.clone()])
                .unwrap();
        let (_, pos) = plan.layout(&[1, 0]).unwrap();
        let target = 3.0f64; // two tags + one-unit RefMod
        let base = 2 + g.target_rows();
        let kf_rows = kf_first.clip.rows();
        assert_eq!(pos[base][0], target as f32);
        assert_eq!(pos[base + kf_rows][0], (target + 23.0 * 5.0 / 3.0) as f32);
        assert_eq!(pos[base + 2 * kf_rows][0], 2.0f32);
        assert_eq!(pos[2][0], target as f32);
        let raw = vec![
            vec![0.1f32; kf_first.clip.rows() * 96],
            vec![0.2f32; kf_last.clip.rows() * 96],
        ];
        let rows = plan.rows();
        let encoded = plan.condition(raw, 2).unwrap();
        assert_eq!(encoded.patches().len(), rows * 96);
        let last_block = &encoded.patches()[2 * kf_first.clip.rows() * 96..];
        let expected_patch = crate::model::patchify_video(&image_rm.latent, 1, 2, 2);
        let random = noise(expected_patch.len(), 2, 2);
        for (i, (&v, &n)) in expected_patch.iter().zip(&random).enumerate() {
            let want = VISUAL_AUG * v + (1. - VISUAL_AUG) * n;
            assert!((last_block[i] - want).abs() < 1e-6);
        }
    }

    #[test]
    fn refmod_validation_rejects_bad_items_and_capacity() {
        let g = Geometry::new(96, 64, 24).unwrap();
        let good = rmod(refmod::Kind::Image, 1, 2, 2, 0.0);
        assert!(Pictures::new_with_refmods(g, 24, vec![], vec![]).is_err());
        // Audio is not rendered by the first version.
        let mut bad = good.clone();
        bad.kind = refmod::Kind::Audio;
        assert!(Pictures::new_with_refmods(g, 24, vec![], vec![bad]).is_err());
        let mut bad = good.clone();
        bad.t = 2;
        assert!(Pictures::new_with_refmods(g, 24, vec![], vec![bad]).is_err());
        let mut bad = good.clone();
        bad.h = 3;
        assert!(Pictures::new_with_refmods(g, 24, vec![], vec![bad]).is_err());
        let mut bad = good.clone();
        bad.latent.pop();
        assert!(Pictures::new_with_refmods(g, 24, vec![], vec![bad]).is_err());
        let mut bad = good.clone();
        bad.latent[0] = f32::NAN;
        assert!(Pictures::new_with_refmods(g, 24, vec![], vec![bad]).is_err());
        // Video t=1 is valid and grouped as a sheet with video time span.
        let v1 = rmod(refmod::Kind::Video, 1, 2, 2, 0.0);
        let plan = Pictures::new_with_refmods(g, 24, vec![], vec![v1]).unwrap();
        let (_, pos) = plan.layout(&[1]).unwrap();
        assert!(((pos[1][0]) - (1.0f32 + 5.0 / 3.0)).abs() < 1e-5);
        assert_eq!(pos[1 + g.target_rows()][0], 1.0f32);
        // Capacity: 65508 one-row video latent frames exceed joint capacity.
        let t = 65508usize;
        let huge = RefModVisual {
            kind: refmod::Kind::Video,
            t,
            h: 2,
            w: 2,
            latent: vec![0.0; 24 * t * 4],
        };
        assert!(Pictures::new_with_refmods(g, 24, vec![], vec![huge]).is_err());
        // joint_rows counts RefMod rows.
        let plan = Pictures::new_with_refmods(g, 24, vec![], vec![good]).unwrap();
        assert_eq!(plan.joint_rows(2).unwrap(), 2 + g.target_rows() + 1);
        assert!(plan.joint_rows(1537).is_err());
    }
}
