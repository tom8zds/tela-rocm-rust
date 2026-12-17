//! Temporal continuation conditions for `render --extend`. Reference rows
//! stay fixed while the target video and audio latents are sampled normally.
use super::*;
use tela_core::video_extend::ExtendCondition;

impl Condition {
    pub(super) fn extend(
        st: &MappedSafeTensors,
        model: &VideoDit,
        plan: &tela_core::video_extend::ExtendPlan,
        tags: &[i32],
        text: &[f32],
        references: Arc<DeviceBuffer>,
        audio_references: Option<Arc<DeviceBuffer>>,
    ) -> Result<Self> {
        Ok(Self {
            forced_audio: false,
            layout: Arc::new(JointLayout::extend(st, model, plan, tags)?),
            layout_no_kf: None,
            keyframe_until: 0.,
            keyframe_video_rows: 0,
            text: DeviceBuffer::upload(&text.iter().copied().map(bits).collect::<Vec<_>>())?,
            references: Some(references),
            audio_references,
        })
    }
}

pub(crate) struct ExtendBranches<'a> {
    pub condition: &'a ExtendCondition,
    pub positive: &'a [i32],
    pub negative: Option<&'a [i32]>,
}

impl ExtendBranches<'_> {
    pub(super) fn rows(&self, g: &Geometry, text: &[f32], neg: Option<&[f32]>) -> Result<usize> {
        let plan = self.condition.plan();
        let target = plan.timing().grid();
        if (g.width, g.height, g.frames) != (target.width, target.height, target.frames)
            || self.positive.len() * HIDDEN != text.len()
            || self.negative.map(|tags| tags.len() * HIDDEN) != neg.map(|v| v.len())
            || self.condition.patches().len() != plan.visual_reference_rows() * 96
        {
            return Err("video continuation conditions do not match target or CFG branches".into());
        }
        match (self.condition.audio_patches(), plan.audio_reference_rows()) {
            (Some(patches), rows) if rows > 0 && patches.len() == rows * 32 => (),
            (None, 0) => (),
            _ => return Err("extend audio reference rows do not match the plan".into()),
        }
        let max = self
            .positive
            .len()
            .max(self.negative.map_or(0, |x| x.len()));
        plan.joint_rows(max)
    }

    pub(super) fn upload(
        &self,
        st: &MappedSafeTensors,
        model: &VideoDit,
        text: &[f32],
        neg: Option<&[f32]>,
    ) -> Result<(Condition, Option<Condition>)> {
        let plan = self.condition.plan();
        let references = Arc::new(DeviceBuffer::upload(self.condition.patches())?);
        let audio_references = self
            .condition
            .audio_patches()
            .map(DeviceBuffer::upload)
            .transpose()?
            .map(Arc::new);
        let branch = |data: &[f32], tags: &[i32]| -> Result<Condition> {
            Condition::extend(
                st,
                model,
                plan,
                tags,
                data,
                references.clone(),
                audio_references.clone(),
            )
        };
        Ok((
            branch(text, self.positive)?,
            neg.zip(self.negative)
                .map(|(x, t)| branch(x, t))
                .transpose()?,
        ))
    }
}
