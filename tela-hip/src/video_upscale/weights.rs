//! Host-side tensor decoding helpers for RelayVSR checkpoints.
//!
//! RelayVSR DiT fixed weights and every Flash VAE weight are converted to BF16
//! (or kept as f32 where the reference keeps f32); only the block linear weights
//! may remain INT8-ConvRot pairs. These helpers read through `MappedSafeTensors`
//! without copying the whole checkpoint into memory.

use tela_core::safetensors::{f16_to_f32, Dtype, MappedSafeTensors};
use tela_core::video_upscale::relayvsr::bf16_u16;

fn tensor<'a>(
    st: &'a MappedSafeTensors,
    name: &str,
) -> Result<&'a tela_core::safetensors::TensorMeta, String> {
    st.meta(name)
        .map_err(|e| format!("RelayVSR tensor {name}: {e}"))
}

/// Read any float tensor and convert it to stored BF16 bits (`u16`).
///
/// BF16 tensors are copied verbatim (their bit pattern is already BF16); F32 and
/// F16 are rounded to nearest-even BF16 as the reference loader does.
pub(crate) fn read_bf16_u16(st: &MappedSafeTensors, name: &str) -> Result<Vec<u16>, String> {
    let meta = tensor(st, name)?;
    let raw = st.bytes(name).map_err(|e| format!("{name}: {e}"))?;
    if raw.len() != meta.numel().saturating_mul(meta.dtype.size()) {
        return Err(format!(
            "{name}: tensor byte length does not match shape/dtype"
        ));
    }
    match meta.dtype {
        Dtype::BF16 => Ok(raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()),
        Dtype::F32 => Ok(raw
            .chunks_exact(4)
            .map(|c| {
                let v = f32::from_le_bytes(c.try_into().unwrap());
                bf16_u16(v)
            })
            .collect()),
        Dtype::F16 => Ok(raw
            .chunks_exact(2)
            .map(|c| {
                let h = u16::from_le_bytes([c[0], c[1]]);
                bf16_u16(f16_to_f32(h))
            })
            .collect()),
        other => Err(format!("{name}: expected float tensor, got {other:?}")),
    }
}

/// Read any float tensor converted to f32.
pub(crate) fn read_f32(st: &MappedSafeTensors, name: &str) -> Result<Vec<f32>, String> {
    st.f32_any(name)
        .map_err(|e| format!("RelayVSR tensor {name}: {e}"))
}

/// Read an I8 tensor's raw bytes (validated by the probe).
pub(crate) fn read_i8_bytes<'a>(st: &'a MappedSafeTensors, name: &str) -> Result<&'a [u8], String> {
    let meta = tensor(st, name)?;
    if meta.dtype != Dtype::I8 {
        return Err(format!("{name}: expected I8, got {:?}", meta.dtype));
    }
    let raw = st.bytes(name).map_err(|e| format!("{name}: {e}"))?;
    if raw.len() != meta.numel() {
        return Err(format!("{name}: I8 byte length mismatch"));
    }
    Ok(raw)
}

/// Read a ConvRot `weight_scale` (scalar or per-output-row) as one f32 per row.
pub(crate) fn read_scale_rows(
    st: &MappedSafeTensors,
    name: &str,
    rows: usize,
) -> Result<Vec<f32>, String> {
    let v = read_f32(st, name)?;
    if v.len() == rows {
        Ok(v)
    } else if v.len() == 1 {
        Ok(vec![v[0]; rows])
    } else {
        Err(format!(
            "{name}: expected scalar or {rows} scales, got {} values",
            v.len()
        ))
    }
}

/// Concatenate BF16 rows for a fused QKV projection (`[q; k; v]`).
pub(crate) fn concat_bf16_rows(parts: &[&[u16]]) -> Vec<u16> {
    let total: usize = parts.iter().map(|p| p.len()).sum();
    let mut out = Vec::with_capacity(total);
    for p in parts {
        out.extend_from_slice(p);
    }
    out
}
