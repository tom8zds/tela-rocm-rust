//! Strict checkpoint header probing for RelayVSR DiT and Flash VAE.

use super::config::*;
use crate::safetensors::{Dtype, MappedSafeTensors, SafeTensors, SafetensorsError, TensorMeta};
use serde_json::Value;

pub trait StSource {
    fn has_tensor(&self, name: &str) -> bool;
    fn tensor_meta(&self, name: &str) -> Result<&TensorMeta, SafetensorsError>;
    fn tensor_bytes(&self, name: &str) -> Result<&[u8], SafetensorsError>;
    fn export_metadata(&self) -> Result<Option<Value>, SafetensorsError> {
        Ok(None)
    }
}

impl StSource for SafeTensors {
    fn has_tensor(&self, name: &str) -> bool {
        self.meta(name).is_ok()
    }
    fn tensor_meta(&self, name: &str) -> Result<&TensorMeta, SafetensorsError> {
        self.meta(name)
    }
    fn tensor_bytes(&self, name: &str) -> Result<&[u8], SafetensorsError> {
        self.bytes(name)
    }
}

impl StSource for MappedSafeTensors {
    fn has_tensor(&self, name: &str) -> bool {
        self.has(name)
    }
    fn tensor_meta(&self, name: &str) -> Result<&TensorMeta, SafetensorsError> {
        self.meta(name)
    }
    fn tensor_bytes(&self, name: &str) -> Result<&[u8], SafetensorsError> {
        self.bytes(name)
    }
    fn export_metadata(&self) -> Result<Option<Value>, SafetensorsError> {
        self.metadata()
    }
}

fn is_float_dtype(d: Dtype) -> bool {
    matches!(d, Dtype::F32 | Dtype::F16 | Dtype::BF16)
}

fn check_tensor_dtype_and_bytes(
    name: &str,
    meta: &TensorMeta,
    float: bool,
) -> Result<(), ParseError> {
    if float && !is_float_dtype(meta.dtype) {
        return Err(ParseError(format!(
            "{name}: expected F32/F16/BF16 dtype, got {:?}",
            meta.dtype
        )));
    }
    if meta.end.saturating_sub(meta.start) != meta.numel().saturating_mul(meta.dtype.size()) {
        return Err(ParseError(format!(
            "{name}: byte length does not match shape/dtype"
        )));
    }
    Ok(())
}

fn required_tensor<'a, S: StSource>(
    st: &'a S,
    name: &str,
    expected: &[usize],
    float: bool,
) -> Result<&'a TensorMeta, ParseError> {
    let meta = st
        .tensor_meta(name)
        .map_err(|e| ParseError(format!("missing or unreadable tensor {name}: {e}")))?;
    if meta.shape != expected {
        return Err(ParseError(format!(
            "{name}: expected shape {expected:?}, got {:?}",
            meta.shape
        )));
    }
    check_tensor_dtype_and_bytes(name, meta, float)?;
    Ok(meta)
}

/// Validate a tensor whose stored shape is a row-major-flat equivalent of `expected`.
///
/// The element count must match `expected` and `shape_ok` must explicitly accept
/// the stored shape (for example leading singleton dimensions, `[1, k, d]` for a
/// flat `[k*d]` modulation table, or `[d, cols, 1, 1]` for a 1x1 conv stored as a
/// linear weight). Dtype and byte-length checks are identical to `required_tensor`.
fn required_tensor_flat<'a, S: StSource>(
    st: &'a S,
    name: &str,
    expected: &[usize],
    shape_ok: impl FnOnce(&[usize]) -> bool,
    float: bool,
) -> Result<&'a TensorMeta, ParseError> {
    let meta = st
        .tensor_meta(name)
        .map_err(|e| ParseError(format!("missing or unreadable tensor {name}: {e}")))?;
    let expected_numel: usize = expected.iter().product();
    if meta.numel() != expected_numel || !shape_ok(&meta.shape) {
        return Err(ParseError(format!(
            "{name}: expected shape {expected:?}, got {:?}",
            meta.shape
        )));
    }
    check_tensor_dtype_and_bytes(name, meta, float)?;
    Ok(meta)
}

fn strip_leading_ones(shape: &[usize]) -> &[usize] {
    let mut start = 0;
    while start < shape.len() && shape[start] == 1 {
        start += 1;
    }
    &shape[start..]
}

/// Accept `[dim]`, `[1, dim]`, `[1, 1, dim]`, ... (leading singletons only).
fn shape_is_leading_singleton_vector(shape: &[usize], dim: usize) -> bool {
    strip_leading_ones(shape) == [dim]
}

/// Accept a flat `[groups * dim]` table or its equivalent `[groups, dim]` layout,
/// with any number of leading singleton dimensions (`[1, groups, dim]`).
fn shape_is_grouped_flat(shape: &[usize], groups: usize, dim: usize) -> bool {
    let shape = strip_leading_ones(shape);
    shape == [groups * dim] || shape == [groups, dim]
}

fn check_linear_float<S: StSource>(
    st: &S,
    stem: &str,
    rows: usize,
    cols: usize,
    bias: bool,
) -> Result<(), ParseError> {
    required_tensor(st, &format!("{stem}.weight"), &[rows, cols], true)?;
    if bias {
        required_tensor(st, &format!("{stem}.bias"), &[rows], true)?;
    }
    Ok(())
}

fn detect_prefix<S: StSource>(st: &S) -> Option<&'static str> {
    for pfx in ["", "model.diffusion_model.", "diffusion_model."] {
        if st.has_tensor(&format!("{pfx}lq_proj_in.conv1.weight"))
            && st.has_tensor(&format!("{pfx}positive_conditioning"))
            && st.has_tensor(&format!("{pfx}patch_embedding.weight"))
            && st.has_tensor(&format!("{pfx}blocks.0.self_attn.q.weight"))
        {
            return Some(pfx);
        }
    }
    None
}

fn isqrt_exact(v: i64) -> Option<i64> {
    if v <= 0 {
        return None;
    }
    let r = (v as f64).sqrt().round() as i64;
    (r * r == v).then_some(r)
}

fn validate_convrot<S: StSource>(
    st: &S,
    stem: &str,
    rows: usize,
    cols: usize,
) -> Result<(), ParseError> {
    if cols == 0 || cols % 256 != 0 {
        return Err(ParseError(format!(
            "{stem}: INT8-ConvRot requires cols > 0 and divisible by 256 (got {cols})"
        )));
    }
    required_tensor(st, &format!("{stem}.weight"), &[rows, cols], false).and_then(|m| {
        if m.dtype != Dtype::I8 {
            return Err(ParseError(format!(
                "{stem}.weight: expected I8 for INT8-ConvRot checkpoint, got {:?}",
                m.dtype
            )));
        }
        Ok(m)
    })?;
    let cq_name = format!("{stem}.comfy_quant");
    let cq = st
        .tensor_meta(&cq_name)
        .map_err(|e| ParseError(format!("{cq_name}: {e}")))?;
    if cq.dtype != Dtype::U8 || cq.shape.len() != 1 {
        return Err(ParseError(format!(
            "{cq_name}: must be 1D U8, got {:?} {:?}",
            cq.dtype, cq.shape
        )));
    }
    let bytes = cq.end - cq.start;
    if bytes == 0 || bytes > 4096 {
        return Err(ParseError(format!(
            "{cq_name}: must contain 1..4096 bytes, got {bytes}"
        )));
    }
    let raw = st
        .tensor_bytes(&cq_name)
        .map_err(|e| ParseError(format!("{cq_name}: {e}")))?;
    let j: Value = serde_json::from_slice(raw)
        .map_err(|e| ParseError(format!("{cq_name}: invalid JSON: {e}")))?;
    let obj = j
        .as_object()
        .ok_or_else(|| ParseError(format!("{cq_name}: not a JSON object")))?;
    match obj.get("format").and_then(Value::as_str) {
        Some("int8_tensorwise") => {}
        Some(other) => {
            return Err(ParseError(format!(
                "{cq_name}: unsupported format '{other}' (expected 'int8_tensorwise')"
            )))
        }
        None => return Err(ParseError(format!("{cq_name}: missing string 'format'"))),
    }
    if obj.get("convrot").and_then(Value::as_bool) != Some(true) {
        return Err(ParseError(format!("{cq_name}: requires convrot=true")));
    }
    if obj.get("convrot_groupsize").and_then(Value::as_i64) != Some(256) {
        return Err(ParseError(format!(
            "{cq_name}: requires convrot_groupsize=256"
        )));
    }
    let scale_name = format!("{stem}.weight_scale");
    let sm = st
        .tensor_meta(&scale_name)
        .map_err(|e| ParseError(format!("{scale_name}: {e}")))?;
    if sm.dtype != Dtype::F32 {
        return Err(ParseError(format!(
            "{scale_name}: must be F32, got {:?}",
            sm.dtype
        )));
    }
    let sh = sm.shape.as_slice();
    let is_scalar = sh.is_empty() || sh == [1] || sh == [1, 1];
    let is_row = sh == [rows] || sh == [rows, 1];
    if !is_scalar && !is_row {
        return Err(ParseError(format!(
            "{scale_name}: unsupported shape {:?} for rows={rows}",
            sm.shape
        )));
    }
    let sraw = st
        .tensor_bytes(&scale_name)
        .map_err(|e| ParseError(format!("{scale_name}: {e}")))?;
    let count = sraw.len() / 4;
    if count != if is_scalar { 1 } else { rows } {
        return Err(ParseError(format!(
            "{scale_name}: unexpected byte size {}",
            sraw.len()
        )));
    }
    for c in sraw.chunks_exact(4) {
        let v = f32::from_le_bytes(c.try_into().unwrap());
        if !v.is_finite() || v <= 0.0 {
            return Err(ParseError(format!(
                "{scale_name}: scale must be finite and positive"
            )));
        }
    }
    Ok(())
}

fn validate_dit_fixed<S: StSource>(st: &S, pfx: &str, cfg: &ArchConfig) -> Result<(), ParseError> {
    let d = cfg.dim as usize;
    let lq1 = cfg.lq_hidden1 as usize;
    let lq2 = cfg.lq_hidden2 as usize;
    let c_in = cfg.lq_conv1_in();
    let text_len = cfg.text_len as usize;
    let text_dim = cfg.text_dim as usize;
    let freq = cfg.freq_dim as usize;

    required_tensor(
        st,
        &format!("{pfx}positive_conditioning"),
        &[text_len, text_dim],
        true,
    )?;
    required_tensor(
        st,
        &format!("{pfx}lq_proj_in.conv1.weight"),
        &[lq1, c_in, 1, 1],
        true,
    )?;
    required_tensor(st, &format!("{pfx}lq_proj_in.conv1.bias"), &[lq1], true)?;
    required_tensor(st, &format!("{pfx}lq_proj_in.norm1.weight"), &[lq1], true)?;
    required_tensor(
        st,
        &format!("{pfx}lq_proj_in.conv2.weight"),
        &[lq2, lq1, 3, 3],
        true,
    )?;
    required_tensor(st, &format!("{pfx}lq_proj_in.conv2.bias"), &[lq2], true)?;
    required_tensor(st, &format!("{pfx}lq_proj_in.norm2.weight"), &[lq2], true)?;
    check_linear_float(st, &format!("{pfx}lq_proj_in.linear"), d, lq2, true)?;
    required_tensor(
        st,
        &format!("{pfx}patch_embedding.weight"),
        &[d, 48, 1, 2, 2],
        true,
    )?;
    required_tensor(st, &format!("{pfx}patch_embedding.bias"), &[d], true)?;
    check_linear_float(st, &format!("{pfx}text_embedding.0"), d, text_dim, true)?;
    check_linear_float(st, &format!("{pfx}text_embedding.2"), d, d, true)?;
    check_linear_float(st, &format!("{pfx}time_embedding.0"), d, freq, true)?;
    check_linear_float(st, &format!("{pfx}time_embedding.2"), d, d, true)?;
    check_linear_float(st, &format!("{pfx}time_projection.1"), 6 * d, d, true)?;
    required_tensor_flat(
        st,
        &format!("{pfx}head.modulation"),
        &[2 * d],
        |shape| shape_is_grouped_flat(shape, 2, d),
        true,
    )?;
    check_linear_float(
        st,
        &format!("{pfx}head.head"),
        4 * cfg.out_channels as usize,
        d,
        true,
    )?;
    Ok(())
}

fn validate_dit_block<S: StSource>(
    st: &S,
    bp: &str,
    cfg: &ArchConfig,
    fmt: WeightFormat,
) -> Result<(), ParseError> {
    let d = cfg.dim as usize;
    let f = cfg.ffn_dim as usize;
    required_tensor_flat(
        st,
        &format!("{bp}modulation"),
        &[6 * d],
        |shape| shape_is_grouped_flat(shape, 6, d),
        true,
    )?;
    for n in [
        "self_attn.norm_q.weight",
        "self_attn.norm_k.weight",
        "cross_attn.norm_q.weight",
        "cross_attn.norm_k.weight",
        "norm3.weight",
        "norm3.bias",
    ] {
        required_tensor(st, &format!("{bp}{n}"), &[d], true)?;
    }
    let linears: [(&str, usize, usize); 10] = [
        ("self_attn.q", d, d),
        ("self_attn.k", d, d),
        ("self_attn.v", d, d),
        ("self_attn.o", d, d),
        ("cross_attn.q", d, d),
        ("cross_attn.k", d, d),
        ("cross_attn.v", d, d),
        ("cross_attn.o", d, d),
        ("ffn.0", f, d),
        ("ffn.2", d, f),
    ];
    for (stem, rows, cols) in linears {
        let name = format!("{bp}{stem}");
        required_tensor(st, &format!("{name}.bias"), &[rows], true)?;
        match fmt {
            WeightFormat::Int8 => validate_convrot(st, &name, rows, cols)?,
            WeightFormat::Bf16 => {
                required_tensor(st, &format!("{name}.weight"), &[rows, cols], true)?;
            }
        }
    }
    Ok(())
}

/// Probe a RelayVSR DiT checkpoint. Returns `Ok(None)` when the required RelayVSR
/// prefix markers are absent (i.e. not this model family).
pub fn probe_arch<S: StSource>(st: &S) -> Result<Option<ArchConfig>, ParseError> {
    let Some(pfx) = detect_prefix(st) else {
        return Ok(None);
    };
    let mut cfg = ArchConfig {
        prefix: pfx.to_string(),
        ..ArchConfig::default()
    };
    let p = |name: &str| format!("{pfx}{name}");
    let conv1 = required_tensor(st, &p("lq_proj_in.conv1.weight"), &[], true).err();
    if conv1.is_some() {
        // shape has dynamic dims: inspect directly
    }
    let conv1 = st
        .tensor_meta(&p("lq_proj_in.conv1.weight"))
        .map_err(|e| ParseError(format!("lq_proj_in.conv1.weight: {e}")))?;
    if !is_float_dtype(conv1.dtype)
        || conv1.shape.len() != 4
        || conv1.shape[2] != 1
        || conv1.shape[3] != 1
    {
        return Err("lq_proj_in.conv1.weight must be a float 1x1 4D conv [out, in, 1, 1]".into());
    }
    let c_in = conv1.shape[1] as i64;
    if c_in <= 0 || c_in % 3 != 0 {
        return Err("lq_proj_in.conv1.weight in_channels must be divisible by 3".into());
    }
    let unshuffle = isqrt_exact(c_in / 3)
        .ok_or_else(|| ParseError("invalid lq_proj_in.conv1 pixel_unshuffle factor".into()))?;
    if unshuffle <= 0 || unshuffle % 4 != 0 {
        return Err("invalid lq_proj_in.conv1 pixel_unshuffle factor".into());
    }
    cfg.upscale_factor = (unshuffle / 4) as i32;
    if cfg.upscale_factor != 2 && cfg.upscale_factor != 4 {
        return Err(format!(
            "RelayVSR x{} is not supported (supported: x2, x4)",
            cfg.upscale_factor
        )
        .into());
    }
    cfg.latent_stride = 16 / cfg.upscale_factor;
    cfg.lq_hidden1 = conv1.shape[0] as i32;
    if cfg.lq_hidden1 <= 0 {
        return Err("lq_proj_in.conv1.weight has empty output channels".into());
    }

    let patch = st
        .tensor_meta(&p("patch_embedding.weight"))
        .map_err(|e| ParseError(format!("patch_embedding.weight: {e}")))?;
    if !is_float_dtype(patch.dtype)
        || patch.shape.len() != 5
        || patch.shape[2] != 1
        || patch.shape[3] != 2
        || patch.shape[4] != 2
    {
        return Err("patch_embedding.weight must have shape [D, C, 1, 2, 2]".into());
    }
    if patch.shape[0] == 0 || patch.shape[0] > i32::MAX as usize {
        return Err("patch_embedding.weight dim is invalid".into());
    }
    cfg.dim = patch.shape[0] as i32;
    cfg.in_channels = patch.shape[1] as i32;
    cfg.out_channels = cfg.in_channels;
    if cfg.dim % 128 != 0 {
        return Err("dim must be a positive multiple of 128".into());
    }
    cfg.head_dim = 128;
    cfg.heads = cfg.dim / 128;
    if cfg.in_channels != 48 {
        return Err("patch_embedding in_channels must be 48".into());
    }

    let conv2 = st
        .tensor_meta(&p("lq_proj_in.conv2.weight"))
        .map_err(|e| ParseError(format!("lq_proj_in.conv2.weight: {e}")))?;
    if !is_float_dtype(conv2.dtype)
        || conv2.shape.len() != 4
        || conv2.shape[1] != cfg.lq_hidden1 as usize
        || conv2.shape[2] != 3
        || conv2.shape[3] != 3
        || conv2.shape[0] == 0
    {
        return Err("lq_proj_in.conv2.weight shape mismatch".into());
    }
    cfg.lq_hidden2 = conv2.shape[0] as i32;
    let lqlin = st
        .tensor_meta(&p("lq_proj_in.linear.weight"))
        .map_err(|e| ParseError(format!("lq_proj_in.linear.weight: {e}")))?;
    if !is_float_dtype(lqlin.dtype)
        || lqlin.shape.len() != 2
        || lqlin.shape[0] != cfg.dim as usize
        || lqlin.shape[1] != cfg.lq_hidden2 as usize
    {
        return Err("lq_proj_in.linear.weight shape mismatch".into());
    }
    let pos = st
        .tensor_meta(&p("positive_conditioning"))
        .map_err(|e| ParseError(format!("positive_conditioning: {e}")))?;
    if !is_float_dtype(pos.dtype)
        || pos.shape.len() != 2
        || pos.shape[0] == 0
        || pos.shape[1] == 0
        || pos.shape[0] > i32::MAX as usize
        || pos.shape[1] > i32::MAX as usize
    {
        return Err("positive_conditioning must be a non-empty 2D float tensor".into());
    }
    cfg.text_len = pos.shape[0] as i32;
    cfg.text_dim = pos.shape[1] as i32;
    let txt0 = st
        .tensor_meta(&p("text_embedding.0.weight"))
        .map_err(|e| ParseError(format!("text_embedding.0.weight: {e}")))?;
    if !is_float_dtype(txt0.dtype) || txt0.shape != vec![cfg.dim as usize, cfg.text_dim as usize] {
        return Err("text_embedding.0.weight shape mismatch".into());
    }
    let time0 = st
        .tensor_meta(&p("time_embedding.0.weight"))
        .map_err(|e| ParseError(format!("time_embedding.0.weight: {e}")))?;
    if !is_float_dtype(time0.dtype)
        || time0.shape.len() != 2
        || time0.shape[0] != cfg.dim as usize
        || time0.shape[1] == 0
        || time0.shape[1] % 2 != 0
        || time0.shape[1] > i32::MAX as usize
    {
        return Err("time_embedding.0.weight shape mismatch".into());
    }
    cfg.freq_dim = time0.shape[1] as i32;
    let head = st
        .tensor_meta(&p("head.head.weight"))
        .map_err(|e| ParseError(format!("head.head.weight: {e}")))?;
    if !is_float_dtype(head.dtype)
        || head.shape != vec![4 * cfg.out_channels as usize, cfg.dim as usize]
    {
        return Err("head.head.weight shape mismatch".into());
    }
    cfg.depth = 0;
    while st.has_tensor(&p(&format!("blocks.{}.self_attn.q.weight", cfg.depth))) {
        cfg.depth += 1;
        if cfg.depth > 1024 {
            return Err("excessive RelayVSR block depth".into());
        }
    }
    if cfg.depth <= 0 {
        return Err("no contiguous blocks.<i>.self_attn.q.weight found".into());
    }
    let ffn0 = st
        .tensor_meta(&p("blocks.0.ffn.0.weight"))
        .map_err(|e| ParseError(format!("blocks.0.ffn.0.weight: {e}")))?;
    if ffn0.shape.len() != 2
        || ffn0.shape[1] != cfg.dim as usize
        || ffn0.shape[0] == 0
        || ffn0.shape[0] > i32::MAX as usize
    {
        return Err("invalid blocks.0.ffn.0.weight shape".into());
    }
    cfg.ffn_dim = ffn0.shape[0] as i32;

    let q0 = st
        .tensor_meta(&p("blocks.0.self_attn.q.weight"))
        .map_err(|e| ParseError(format!("blocks.0.self_attn.q.weight: {e}")))?;
    cfg.weight_format = match q0.dtype {
        Dtype::I8 => WeightFormat::Int8,
        Dtype::BF16 | Dtype::F16 | Dtype::F32 => WeightFormat::Bf16,
        other => {
            return Err(format!("unsupported block weight dtype {other:?}").into());
        }
    };

    validate_dit_fixed(st, pfx, &cfg)?;
    for i in 0..cfg.depth {
        validate_dit_block(st, &p(&format!("blocks.{i}.")), &cfg, cfg.weight_format)?;
    }
    Ok(Some(cfg))
}

fn config_json_value<S: StSource>(st: &S, tag: &str) -> Result<Value, ParseError> {
    let meta = st
        .export_metadata()
        .map_err(|e| ParseError(format!("{tag}: failed to read __metadata__: {e}")))?;
    let Some(obj) = meta else {
        return Err(format!(
            "{tag}: missing required __metadata__.config JSON (upscale_factor check)"
        )
        .into());
    };
    let Some(cfg) = obj.get("config").and_then(Value::as_str) else {
        return Err(format!(
            "{tag}: missing required __metadata__.config JSON (upscale_factor check)"
        )
        .into());
    };
    if cfg.is_empty() {
        return Err(format!(
            "{tag}: missing required __metadata__.config JSON (upscale_factor check)"
        )
        .into());
    }
    let j: Value = serde_json::from_str(cfg).map_err(|e| {
        ParseError(format!(
            "{tag}: failed to parse Flash VAE metadata config JSON: {e}"
        ))
    })?;
    if !j.is_object() {
        return Err(format!("{tag}: Flash VAE metadata config is not a JSON object").into());
    }
    Ok(j)
}

fn parse_window_pair(sa: &Value, key: &str) -> Result<Option<(i32, i32)>, ParseError> {
    let Some(v) = sa.get(key) else {
        return Ok(None);
    };
    let arr = v.as_array().ok_or_else(|| {
        ParseError(format!(
            "spatial_attention.{key} must be an array of 2 integers"
        ))
    })?;
    if arr.len() != 2 {
        return Err(format!("spatial_attention.{key} must have 2 entries").into());
    }
    let a = arr[0]
        .as_i64()
        .ok_or_else(|| ParseError(format!("spatial_attention.{key}[0] must be an integer")))?;
    let b = arr[1]
        .as_i64()
        .ok_or_else(|| ParseError(format!("spatial_attention.{key}[1] must be an integer")))?;
    if a <= 0 || b <= 0 || a > i32::MAX as i64 || b > i32::MAX as i64 {
        return Err(format!("spatial_attention.{key} values must be positive").into());
    }
    Ok(Some((a as i32, b as i32)))
}

/// Probe and validate a RelayVSR Flash VAE checkpoint against the DiT scale.
pub fn probe_flash_config<S: StSource>(
    st: &S,
    expected_upscale_factor: i32,
) -> Result<FlashConfig, ParseError> {
    let tag = "RelayVSR Flash VAE";
    let j = config_json_value(st, tag)?;
    let up = j
        .get("upscale_factor")
        .and_then(Value::as_i64)
        .ok_or_else(|| {
            ParseError(
                "RelayVSR Flash VAE metadata config is missing integer upscale_factor".into(),
            )
        })?;
    if up <= 0 || up > 8 {
        return Err(
            format!("RelayVSR Flash VAE metadata config upscale_factor x{up} is invalid").into(),
        );
    }
    let mut cfg = FlashConfig {
        upscale_factor: up as i32,
        ..FlashConfig::default()
    };
    if let Some(sa) = j.get("spatial_attention") {
        if !sa.is_object() {
            return Err("RelayVSR Flash VAE metadata spatial_attention must be an object".into());
        }
        if let Some((h, w)) = parse_window_pair(sa, "video_window_size")? {
            cfg.vid_win_h = h;
            cfg.vid_win_w = w;
        }
        if let Some((h, w)) = parse_window_pair(sa, "condition_self_window_size")? {
            cfg.cond_win_h = h;
            cfg.cond_win_w = w;
        }
    }
    if cfg.upscale_factor != expected_upscale_factor {
        return Err(format!(
            "Flash VAE upscale_factor (x{}) does not match DiT upscale_factor (x{expected_upscale_factor})",
            cfg.upscale_factor
        )
        .into());
    }
    if cfg.upscale_factor != 2 && cfg.upscale_factor != 4 {
        return Err(format!(
            "Flash VAE upscale_factor x{} is not supported",
            cfg.upscale_factor
        )
        .into());
    }
    cfg.latent_stride = 16 / cfg.upscale_factor;

    let proj = st
        .tensor_meta("condition_encoder.projection.weight")
        .map_err(|e| ParseError(format!("condition_encoder.projection.weight: {e}")))?;
    if !is_float_dtype(proj.dtype)
        || proj.shape.len() != 4
        || proj.shape[2] != 1
        || proj.shape[3] != 1
        || proj.shape[0] == 0
    {
        return Err("condition_encoder.projection.weight must be 1x1 conv".into());
    }
    cfg.dim = proj.shape[0] as i32;
    cfg.latent_channels = proj.shape[1] as i32;
    if cfg.latent_channels != 48 {
        return Err("Flash VAE latent_channels must be 48".into());
    }
    required_tensor(
        st,
        "condition_encoder.projection.bias",
        &[cfg.dim as usize],
        true,
    )?;
    required_tensor(st, "lr_encoder.layers.0.weight", &[64, 3, 3, 3], true)?;
    required_tensor(st, "lr_encoder.layers.0.bias", &[64], true)?;
    required_tensor(st, "lr_encoder.layers.2.weight", &[128, 64, 3, 3], true)?;
    required_tensor(st, "lr_encoder.layers.2.bias", &[128], true)?;
    required_tensor(st, "lr_encoder.layers.4.weight", &[128, 128, 3, 3], true)?;
    required_tensor(st, "lr_encoder.layers.4.bias", &[128], true)?;
    let lr6 = st
        .tensor_meta("lr_encoder.layers.6.weight")
        .map_err(|e| ParseError(format!("lr_encoder.layers.6.weight: {e}")))?;
    let lr6_d = cfg.dim as usize;
    let lr6_linear = lr6.shape == [lr6_d, 128];
    let lr6_1x1_conv = lr6.shape == [lr6_d, 128, 1, 1];
    if !is_float_dtype(lr6.dtype) || (!lr6_linear && !lr6_1x1_conv) {
        return Err("lr_encoder.layers.6.weight shape mismatch".into());
    }
    check_tensor_dtype_and_bytes("lr_encoder.layers.6.weight", lr6, true)?;
    required_tensor(st, "lr_encoder.layers.6.bias", &[cfg.dim as usize], true)?;
    required_tensor(st, "lr_encoder.norm.weight", &[cfg.dim as usize], true)?;
    required_tensor(
        st,
        "condition_encoder.norm.weight",
        &[cfg.dim as usize],
        true,
    )?;
    let td = cfg.dim as usize;
    required_tensor_flat(
        st,
        "video_type_embedding",
        &[td],
        |shape| shape_is_leading_singleton_vector(shape, td),
        true,
    )?;
    required_tensor_flat(
        st,
        "condition_type_embedding",
        &[td],
        |shape| shape_is_leading_singleton_vector(shape, td),
        true,
    )?;
    let kn0 = st
        .tensor_meta("backbone.blocks.0.attention.key_norm.weight")
        .map_err(|e| ParseError(format!("backbone.blocks.0.attention.key_norm.weight: {e}")))?;
    if !is_float_dtype(kn0.dtype)
        || kn0.shape.len() != 1
        || kn0.shape[0] == 0
        || kn0.shape[0] > 256
        || cfg.dim % kn0.shape[0] as i32 != 0
    {
        return Err("backbone.blocks.0.attention.key_norm.weight shape mismatch".into());
    }
    cfg.head_dim = kn0.shape[0] as i32;
    if cfg.head_dim != 64 {
        return Err(format!(
            "Flash VAE head_dim {} is not supported (this implementation implements head_dim=64 as in RelayVSR)",
            cfg.head_dim
        )
        .into());
    }
    cfg.num_heads = cfg.dim / cfg.head_dim;
    let ck0 = st
        .tensor_meta("backbone.blocks.0.attention.condition_key.weight")
        .map_err(|e| {
            ParseError(format!(
                "backbone.blocks.0.attention.condition_key.weight: {e}"
            ))
        })?;
    if !is_float_dtype(ck0.dtype)
        || ck0.shape.len() != 2
        || ck0.shape[1] != cfg.dim as usize
        || ck0.shape[0] == 0
        || ck0.shape[0] % cfg.head_dim as usize != 0
    {
        return Err("backbone.blocks.0.attention.condition_key.weight shape mismatch".into());
    }
    cfg.kv_groups = (ck0.shape[0] / cfg.head_dim as usize) as i32;
    if cfg.kv_groups <= 0 || cfg.num_heads % cfg.kv_groups != 0 {
        return Err("invalid Flash VAE GQA head ratio".into());
    }
    let ff0 = st
        .tensor_meta("backbone.blocks.0.feed_forward.gate_up_proj.weight")
        .map_err(|e| {
            ParseError(format!(
                "backbone.blocks.0.feed_forward.gate_up_proj.weight: {e}"
            ))
        })?;
    if !is_float_dtype(ff0.dtype)
        || ff0.shape.len() != 2
        || ff0.shape[1] != cfg.dim as usize
        || ff0.shape[0] == 0
        || ff0.shape[0] % 2 != 0
    {
        return Err("backbone.blocks.0.feed_forward.gate_up_proj.weight shape mismatch".into());
    }
    cfg.hidden_dim = (ff0.shape[0] / 2) as i32;
    let sh0 = st
        .tensor_meta("spatial_head.0.weight")
        .map_err(|e| ParseError(format!("spatial_head.0.weight: {e}")))?;
    if !is_float_dtype(sh0.dtype)
        || sh0.shape.len() != 2
        || sh0.shape[1] != cfg.dim as usize
        || sh0.shape[0] == 0
    {
        return Err("spatial_head.0.weight shape mismatch".into());
    }
    cfg.spatial_head_dim = sh0.shape[0] as i32;
    required_tensor(
        st,
        "spatial_head.0.bias",
        &[cfg.spatial_head_dim as usize],
        true,
    )?;
    required_tensor(
        st,
        "residual_projection.weight",
        &[
            FLASH_RESIDUAL_CHANNELS as usize,
            cfg.spatial_head_dim as usize,
        ],
        true,
    )?;
    required_tensor(
        st,
        "residual_projection.bias",
        &[FLASH_RESIDUAL_CHANNELS as usize],
        true,
    )?;

    cfg.depth = 0;
    while st.has_tensor(&format!(
        "backbone.blocks.{}.attention.query.weight",
        cfg.depth
    )) {
        cfg.depth += 1;
        if cfg.depth > 256 {
            return Err("excessive Flash VAE block depth".into());
        }
    }
    if cfg.depth <= 0 {
        return Err("no contiguous backbone.blocks.<i> found in Flash VAE".into());
    }
    let d = cfg.dim as usize;
    let kv = cfg.kv_dim();
    let hd = cfg.hidden_dim as usize;
    let sh = cfg.spatial_head_dim as usize;
    for i in 0..cfg.depth {
        let bp = format!("backbone.blocks.{i}.");
        required_tensor(st, &format!("{bp}attention_norm.weight"), &[d], true)?;
        required_tensor(st, &format!("{bp}feed_forward_norm.weight"), &[d], true)?;
        check_linear_float(st, &format!("{bp}attention.query"), d, d, true)?;
        check_linear_float(st, &format!("{bp}attention.key"), kv, d, true)?;
        check_linear_float(st, &format!("{bp}attention.value"), kv, d, true)?;
        check_linear_float(st, &format!("{bp}attention.condition_key"), kv, d, true)?;
        check_linear_float(st, &format!("{bp}attention.condition_value"), kv, d, true)?;
        required_tensor(
            st,
            &format!("{bp}attention.key_norm.weight"),
            &[cfg.head_dim as usize],
            true,
        )?;
        required_tensor(
            st,
            &format!("{bp}attention.value_norm.weight"),
            &[cfg.head_dim as usize],
            true,
        )?;
        check_linear_float(st, &format!("{bp}attention.output"), d, d, true)?;
        required_tensor(
            st,
            &format!("{bp}feed_forward.gate_up_proj.weight"),
            &[2 * hd, d],
            true,
        )?;
        required_tensor(st, &format!("{bp}feed_forward.down.weight"), &[d, hd], true)?;
    }
    let _ = sh;
    Ok(cfg)
}
