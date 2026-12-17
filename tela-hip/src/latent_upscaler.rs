//! HIP implementation of the H3 3D-Conv latent upscaler.
//!
//! Host-side probing, checkpoint validation, schedule/memory planning and the
//! reference CPU forward live in [`tela_core::latent_upscaler`]. This module
//! owns device buffers and the HIP kernels that mirror the same layout and
//! numerical contract (BF16 storage, FP32 accumulation, GroupNorm with folded
//! AdaGN, temporal depthwise + pointwise convs, and bilinear latent resize).
//!
//! The full forward is deterministic and shape-validated before any device
//! allocation. Weight loading supports both the resident (all transposed conv
//! weights on device) and streaming (one raw weight slot re-uploaded and
//! transposed per layer) plans selected by `plan_upscaler_memory`.

use std::ffi::c_void;
use std::path::Path;

use tela_core::latent_upscaler::{
    f32_to_bf16_bits, probe_path, resolve_upscale_target_size, silu_f32,
    transpose_conv3d_weight_to_bf16, upscaler_activation_bytes, upscaler_slab_bounds,
    LatentUpscalerConfig, UpscalerBlockKind, UpscalerMemPlan, LATENTS_MEAN, LATENTS_STD,
    LATENT_CHANNELS,
};
use tela_core::safetensors::MappedSafeTensors;
use tela_core::Dtype;

use crate::{hip_error, DeviceBuffer};

type Res<T> = Result<T, String>;

extern "C" {
    fn tela_lu_renorm(
        src: *const c_void,
        mean: *const c_void,
        std_dev: *const c_void,
        dst: *mut c_void,
        total: i64,
        thw: i64,
        c_in: i32,
        c_padded: i32,
    ) -> i32;
    fn tela_lu_unrenorm(
        src: *const c_void,
        mean: *const c_void,
        std_dev: *const c_void,
        dst: *mut c_void,
        total: i64,
        thw: i64,
        c_out: i32,
    ) -> i32;
    fn tela_lu_transpose_conv3d(
        src: *const c_void,
        dtype: i32,
        dst: *mut c_void,
        c_out: i32,
        c_in: i32,
        c_in_pad: i32,
        kt: i32,
    ) -> i32;
    fn tela_lu_gn_stats(
        x: *const c_void,
        stats: *mut c_void,
        thw: i64,
        channels: i32,
        groups: i32,
        eps: f32,
    ) -> i32;
    fn tela_lu_gn_apply(
        x: *const c_void,
        stats: *const c_void,
        weight: *const c_void,
        bias: *const c_void,
        out: *mut c_void,
        count: i64,
        channels: i32,
        groups: i32,
        silu: i32,
        fast_mode: i32,
    ) -> i32;
    fn tela_lu_conv3d(
        x: *const c_void,
        weight: *const c_void,
        bias: *const c_void,
        residual: *const c_void,
        out: *mut c_void,
        frames: i32,
        frames_in: i32,
        h: i32,
        w: i32,
        c_in_pad: i32,
        c_out: i32,
        pad_t: i32,
    ) -> i32;
    fn tela_lu_dense_gemm(
        x: *const c_void,
        w: *const c_void,
        bias: *const c_void,
        y: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
    ) -> i32;
    fn tela_lu_temporal_dwconv(
        src: *const c_void,
        weight: *const c_void,
        bias: *const c_void,
        dst: *mut c_void,
        frames_in: i32,
        frames_out: i32,
        t_offset: i32,
        hw: i64,
        channels: i32,
        kt: i32,
    ) -> i32;
    fn tela_lu_resize(
        src: *const c_void,
        dst: *mut c_void,
        frames: i32,
        h_in: i32,
        w_in: i32,
        h_out: i32,
        w_out: i32,
        channels: i32,
    ) -> i32;
    fn tela_lu_add_inplace(dst: *mut c_void, src: *const c_void, count: i64) -> i32;
}

fn chk(rc: i32, what: &str) -> Res<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(format!(
            "latent_upscaler kernel {what} failed: {}",
            hip_error(rc)
        ))
    }
}

/// Execution overrides mirroring `UpscaleExecOpts` in the reference.
#[derive(Debug, Clone, Default)]
pub struct UpscaleExecOptions {
    /// Available VRAM the planner may use without parking peer allocations.
    pub avail_no_evict_bytes: Option<usize>,
    /// Available VRAM after parking peers.
    pub avail_after_park_bytes: Option<usize>,
    /// Force a temporal slab size (> 0 overrides the plan).
    pub force_slab: usize,
    /// Force resident or streaming weights.
    pub force_resident: Option<bool>,
}

/// Validate shapes, probe the checkpoint and select the memory tier without
/// touching the device. Mirrors `LatentUpscaler::probe` + `plan_upscaler_memory`.
pub fn probe_and_plan(
    checkpoint: &Path,
    t: usize,
    h1: usize,
    w1: usize,
    h2: usize,
    w2: usize,
    opts: &UpscaleExecOptions,
) -> Res<(LatentUpscalerConfig, UpscalerMemPlan)> {
    if t == 0 || h1 == 0 || w1 == 0 || h2 == 0 || w2 == 0 {
        return Err("latent_upscaler: invalid latent shape".into());
    }
    if t > i32::MAX as usize
        || h1 > i32::MAX as usize
        || w1 > i32::MAX as usize
        || h2 > i32::MAX as usize
        || w2 > i32::MAX as usize
        || t.checked_mul(h1.max(h2))
            .and_then(|n| n.checked_mul(w1.max(w2)))
            .is_none_or(|n| n > i32::MAX as usize)
    {
        return Err("latent_upscaler: latent shape exceeds implementation limits".into());
    }
    let cfg = probe_path(checkpoint)?;
    let avail_no_evict = opts.avail_no_evict_bytes.unwrap_or_else(|| {
        let (free, _total) = crate::vram_info();
        free.saturating_sub(crate::DEFAULT_RESERVE_BYTES) as usize
    });
    let avail_after_park = opts.avail_after_park_bytes.unwrap_or(avail_no_evict);
    let mut plan = tela_core::latent_upscaler::plan_upscaler_memory(
        &cfg,
        t,
        h1,
        w1,
        h2,
        w2,
        avail_no_evict,
        avail_after_park,
    );
    if let Some(resident) = opts.force_resident {
        plan.resident = resident;
        plan.weight_bytes = if resident {
            cfg.resident_weight_bytes
        } else {
            cfg.stream_weight_bytes
        };
        plan.needs_park = false;
    }
    if opts.force_slab > 0 {
        plan.slab = opts.force_slab;
        plan.activation_bytes = upscaler_activation_bytes(&cfg, t, h1, w1, h2, w2, plan.slab);
    }
    plan.total_vram_bytes = plan.weight_bytes + plan.activation_bytes;
    Ok((cfg, plan))
}

fn dtype_code(dtype: Dtype) -> Res<i32> {
    match dtype {
        Dtype::F32 => Ok(0),
        Dtype::F16 => Ok(1),
        Dtype::BF16 => Ok(2),
        other => Err(format!(
            "latent_upscaler: unsupported weight dtype {other:?}"
        )),
    }
}

fn read_f32(st: &MappedSafeTensors, name: &str) -> Res<Vec<f32>> {
    st.f32_any(name)
        .map_err(|e| format!("latent_upscaler: cannot read {name}: {e}"))
}

fn upload_f32(st: &MappedSafeTensors, name: &str) -> Res<DeviceBuffer> {
    let values = read_f32(st, name)?;
    DeviceBuffer::upload(&values)
}

fn upload_bf16_values(values: &[f32]) -> Res<DeviceBuffer> {
    let bits: Vec<u16> = values.iter().map(|v| f32_to_bf16_bits(*v)).collect();
    DeviceBuffer::upload(&bits)
}

fn upload_conv_weight(
    st: &MappedSafeTensors,
    name: &str,
    c_out: usize,
    c_in: usize,
    c_in_pad: usize,
) -> Res<DeviceBuffer> {
    let raw = read_f32(st, name)?;
    let expected = c_out * c_in * 27;
    if raw.len() != expected {
        return Err(format!(
            "latent_upscaler: {name} has {} values, expected {expected}",
            raw.len()
        ));
    }
    let bits = transpose_conv3d_weight_to_bf16(&raw, c_out, c_in, c_in_pad, 3);
    DeviceBuffer::upload(&bits)
}

fn compute_scale_embedding(
    st: &MappedSafeTensors,
    cfg: &LatentUpscalerConfig,
    scale: f32,
) -> Res<Vec<f32>> {
    let e_dim = cfg.emb_channels;
    let w0 = read_f32(st, "embed.0.weight")?;
    let b0 = read_f32(st, "embed.0.bias")?;
    let w2 = read_f32(st, "embed.2.weight")?;
    let b2 = read_f32(st, "embed.2.bias")?;
    let x0 = scale - 1.0;
    let mut h0 = vec![0f32; e_dim];
    for i in 0..e_dim {
        h0[i] = silu_f32(w0[i] * x0 + b0[i]);
    }
    let mut e_tilde = vec![0f32; e_dim];
    for i in 0..e_dim {
        let mut acc = b2[i];
        for j in 0..e_dim {
            acc += w2[i * e_dim + j] * h0[j];
        }
        e_tilde[i] = silu_f32(acc);
    }
    Ok(e_tilde)
}

fn fold_adagn(
    st: &MappedSafeTensors,
    prefix: &str,
    e_tilde: &[f32],
    channels: usize,
) -> Res<(Vec<f32>, Vec<f32>)> {
    let e_dim = e_tilde.len();
    let emb_w = read_f32(st, &format!("{prefix}emb_layers.1.weight"))?;
    let emb_b = read_f32(st, &format!("{prefix}emb_layers.1.bias"))?;
    let nw = read_f32(st, &format!("{prefix}out_norm.weight"))?;
    let nb = read_f32(st, &format!("{prefix}out_norm.bias"))?;
    let mut w_out = vec![0f32; channels];
    let mut b_out = vec![0f32; channels];
    for i in 0..channels {
        let mut gamma = emb_b[i];
        let mut beta = emb_b[channels + i];
        let r_g = i * e_dim;
        let r_b = (channels + i) * e_dim;
        for j in 0..e_dim {
            gamma += emb_w[r_g + j] * e_tilde[j];
            beta += emb_w[r_b + j] * e_tilde[j];
        }
        let one_plus_g = 1.0 + gamma;
        w_out[i] = nw[i] * one_plus_g;
        b_out[i] = nb[i] * one_plus_g + beta;
    }
    Ok((w_out, b_out))
}

struct ResStatic {
    in_norm_w: DeviceBuffer,
    in_norm_b: DeviceBuffer,
    in_conv_b: DeviceBuffer,
    out_norm_w: DeviceBuffer,
    out_norm_b: DeviceBuffer,
    out_conv_b: DeviceBuffer,
}

struct TcStatic {
    norm_w: DeviceBuffer,
    norm_b: DeviceBuffer,
    dw_w: DeviceBuffer,
    dw_b: DeviceBuffer,
    pw_w: DeviceBuffer,
    pw_b: DeviceBuffer,
}

struct StreamState {
    pieces: Vec<(String, i32)>,
    raw_slot: DeviceBuffer,
    conv_w: DeviceBuffer,
    slot_bytes: usize,
}

struct GpuWeights {
    latents_mean: DeviceBuffer,
    latents_std: DeviceBuffer,
    conv_in_w: DeviceBuffer,
    conv_in_b: DeviceBuffer,
    norm_out_w: DeviceBuffer,
    norm_out_b: DeviceBuffer,
    conv_out_w: DeviceBuffer,
    conv_out_b: DeviceBuffer,
    res_static: Vec<ResStatic>,
    tc_static: Vec<TcStatic>,
    res_conv: Vec<DeviceBuffer>,
    stream: Option<StreamState>,
}

impl GpuWeights {
    fn load(
        st: &MappedSafeTensors,
        cfg: &LatentUpscalerConfig,
        scale: f32,
        resident: bool,
    ) -> Res<Self> {
        let c = cfg.channels;
        let c_in = cfg.in_channels;
        let c_in_pad = cfg.c_in_padded();
        let e_tilde = compute_scale_embedding(st, cfg, scale)?;

        let latents_mean = DeviceBuffer::upload(&LATENTS_MEAN[..])?;
        let latents_std = DeviceBuffer::upload(&LATENTS_STD[..])?;
        let conv_in_w = upload_conv_weight(st, "conv_in.weight", c, c_in, c_in_pad)?;
        let conv_in_b = upload_f32(st, "conv_in.bias")?;
        let norm_out_w = upload_f32(st, "norm_out.weight")?;
        let norm_out_b = upload_f32(st, "norm_out.bias")?;
        let conv_out_w = upload_conv_weight(st, "conv_out.weight", c_in, c, c)?;
        let conv_out_b = upload_f32(st, "conv_out.bias")?;

        let mut res_static = Vec::new();
        let mut tc_static = Vec::new();
        let mut res_conv = Vec::new();
        let mut pieces = Vec::new();
        let slot_bytes = cfg.max_raw_conv_bytes.div_ceil(256) * 256;
        let mut push_stream_piece = |name: String| -> Res<()> {
            let meta = st
                .meta(&name)
                .map_err(|e| format!("latent_upscaler: cannot read {name}: {e}"))?;
            let bytes = meta.end.saturating_sub(meta.start);
            if bytes > slot_bytes {
                return Err(format!(
                    "latent_upscaler: tensor {name} ({bytes} bytes) exceeds raw slot ({slot_bytes})"
                ));
            }
            pieces.push((name, dtype_code(meta.dtype)?));
            Ok(())
        };

        for (stage, kinds) in [
            ("in_blocks", &cfg.in_blocks),
            ("out_blocks", &cfg.out_blocks),
        ] {
            for (idx, kind) in kinds.iter().enumerate() {
                let pfx = format!("{stage}.{idx}.");
                match kind {
                    UpscalerBlockKind::ResBlock => {
                        let in_norm_w = upload_f32(st, &format!("{pfx}in_layers.0.weight"))?;
                        let in_norm_b = upload_f32(st, &format!("{pfx}in_layers.0.bias"))?;
                        let in_conv_b = upload_f32(st, &format!("{pfx}in_layers.2.bias"))?;
                        let (out_norm_w_vals, out_norm_b_vals) = fold_adagn(st, &pfx, &e_tilde, c)?;
                        let out_norm_w = DeviceBuffer::upload(&out_norm_w_vals)?;
                        let out_norm_b = DeviceBuffer::upload(&out_norm_b_vals)?;
                        let out_conv_b = upload_f32(st, &format!("{pfx}out_layers.2.bias"))?;
                        res_static.push(ResStatic {
                            in_norm_w,
                            in_norm_b,
                            in_conv_b,
                            out_norm_w,
                            out_norm_b,
                            out_conv_b,
                        });
                        if resident {
                            res_conv.push(upload_conv_weight(
                                st,
                                &format!("{pfx}in_layers.2.weight"),
                                c,
                                c,
                                c,
                            )?);
                            res_conv.push(upload_conv_weight(
                                st,
                                &format!("{pfx}out_layers.2.weight"),
                                c,
                                c,
                                c,
                            )?);
                        } else {
                            push_stream_piece(format!("{pfx}in_layers.2.weight"))?;
                            push_stream_piece(format!("{pfx}out_layers.2.weight"))?;
                        }
                    }
                    UpscalerBlockKind::TemporalConv => {
                        let norm_w = upload_f32(st, &format!("{pfx}norm.weight"))?;
                        let norm_b = upload_f32(st, &format!("{pfx}norm.bias"))?;
                        let dw_w = upload_f32(st, &format!("{pfx}dwconv.weight"))?;
                        let dw_b = upload_f32(st, &format!("{pfx}dwconv.bias"))?;
                        let pw_w =
                            upload_bf16_values(&read_f32(st, &format!("{pfx}pwconv.weight"))?)?;
                        let pw_b =
                            upload_bf16_values(&read_f32(st, &format!("{pfx}pwconv.bias"))?)?;
                        tc_static.push(TcStatic {
                            norm_w,
                            norm_b,
                            dw_w,
                            dw_b,
                            pw_w,
                            pw_b,
                        });
                    }
                }
            }
        }
        let stream = if resident {
            if res_conv.len() != cfg.total_res_blocks() * 2 {
                return Err("latent_upscaler: resident weight count mismatch".into());
            }
            None
        } else {
            if pieces.len() != cfg.total_res_blocks() * 2 {
                return Err("latent_upscaler: stream piece count mismatch".into());
            }
            let conv_w_bytes = 3 * c * 9 * c * 2;
            Some(StreamState {
                pieces,
                raw_slot: DeviceBuffer::new(slot_bytes.max(1))?,
                conv_w: DeviceBuffer::new(conv_w_bytes)?,
                slot_bytes,
            })
        };
        Ok(Self {
            latents_mean,
            latents_std,
            conv_in_w,
            conv_in_b,
            norm_out_w,
            norm_out_b,
            conv_out_w,
            conv_out_b,
            res_static,
            tc_static,
            res_conv,
            stream,
        })
    }

    /// Return a device pointer to the transposed BF16 weight for `piece_idx`.
    /// In streaming mode this uploads the raw checkpoint tensor into the slot
    /// and runs the transposition kernel; ordering on the default HIP stream
    /// makes it visible to the following conv launches.
    fn conv_weight(
        &mut self,
        st: &MappedSafeTensors,
        piece_idx: usize,
        channels: usize,
    ) -> Res<*const c_void> {
        if let Some(stream) = self.stream.as_mut() {
            let (name, dtype) = stream.pieces.get(piece_idx).ok_or_else(|| {
                format!("latent_upscaler: stream weight piece {piece_idx} out of range")
            })?;
            let raw = st
                .bytes(name)
                .map_err(|e| format!("latent_upscaler: cannot read {name}: {e}"))?;
            if raw.len() > stream.slot_bytes {
                return Err(format!(
                    "latent_upscaler: weight {name} ({} bytes) exceeds raw slot ({})",
                    raw.len(),
                    stream.slot_bytes
                ));
            }
            stream.raw_slot.write_at(0, raw)?;
            chk(
                unsafe {
                    tela_lu_transpose_conv3d(
                        stream.raw_slot.ptr,
                        *dtype,
                        stream.conv_w.ptr,
                        channels as i32,
                        channels as i32,
                        channels as i32,
                        3,
                    )
                },
                "transpose_conv3d_weight",
            )?;
            Ok(stream.conv_w.ptr)
        } else {
            let buf = self.res_conv.get(piece_idx).ok_or_else(|| {
                format!("latent_upscaler: resident weight piece {piece_idx} out of range")
            })?;
            Ok(buf.ptr)
        }
    }
}

fn ptr_at(buf: &DeviceBuffer, offset: usize) -> *mut c_void {
    debug_assert!(offset <= buf.bytes, "offset {offset} beyond {}", buf.bytes);
    unsafe { buf.ptr.cast::<u8>().add(offset).cast() }
}

fn gn_fast_mode(channels: usize, groups: usize) -> i32 {
    if channels == 0
        || groups == 0
        || !channels.is_multiple_of(groups)
        || !channels.is_multiple_of(8)
    {
        return 0;
    }
    let c_vec8 = channels / 8;
    let pow2 = c_vec8 > 0 && c_vec8 <= 256 && (c_vec8 & (c_vec8 - 1)) == 0;
    let c_per_g = channels / groups;
    let ok = pow2 && (c_per_g == 4 || ((c_per_g & 7) == 0 && groups <= 256));
    i32::from(ok)
}

fn gn_stats(
    x: &DeviceBuffer,
    stats: &DeviceBuffer,
    thw: usize,
    channels: usize,
    groups: usize,
    eps: f32,
) -> Res<()> {
    chk(
        unsafe {
            tela_lu_gn_stats(
                x.ptr,
                stats.ptr,
                thw as i64,
                channels as i32,
                groups as i32,
                eps,
            )
        },
        "group_norm_stats",
    )
}

#[allow(clippy::too_many_arguments)]
fn slabbed_gn_conv(
    x: &DeviceBuffer,
    stats: &DeviceBuffer,
    gn_w: &DeviceBuffer,
    gn_b: &DeviceBuffer,
    weight: *const c_void,
    conv_b: &DeviceBuffer,
    residual: Option<&DeviceBuffer>,
    out: &DeviceBuffer,
    norm_buf: &DeviceBuffer,
    t: usize,
    hh: usize,
    ww: usize,
    c_in: usize,
    c_out: usize,
    groups: usize,
    slab: usize,
    fast_mode: i32,
) -> Res<()> {
    let hw = hh * ww;
    let frame_in_bytes = hw * c_in * 2;
    let frame_out_bytes = hw * c_out * 2;
    let mut t0 = 0usize;
    while t0 < t {
        let sb = upscaler_slab_bounds(t0, slab, t, 1);
        let n_in = sb.b - sb.a;
        let n_out = sb.t1 - sb.t0;
        let x_slab = ptr_at(x, sb.a * frame_in_bytes);
        chk(
            unsafe {
                tela_lu_gn_apply(
                    x_slab,
                    stats.ptr,
                    gn_w.ptr,
                    gn_b.ptr,
                    norm_buf.ptr,
                    (n_in * hw * c_in) as i64,
                    c_in as i32,
                    groups as i32,
                    1,
                    fast_mode,
                )
            },
            "group_norm_apply",
        )?;
        let out_slab = ptr_at(out, sb.t0 * frame_out_bytes);
        let residual_ptr = match residual {
            Some(r) => ptr_at(r, sb.t0 * frame_out_bytes) as *const c_void,
            None => std::ptr::null(),
        };
        chk(
            unsafe {
                tela_lu_conv3d(
                    norm_buf.ptr,
                    weight,
                    conv_b.ptr,
                    residual_ptr,
                    out_slab,
                    n_out as i32,
                    n_in as i32,
                    hh as i32,
                    ww as i32,
                    c_in as i32,
                    c_out as i32,
                    sb.pad_t as i32,
                )
            },
            "conv3d",
        )?;
        t0 += slab.max(1);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_stage_blocks(
    cfg: &LatentUpscalerConfig,
    kinds: &[UpscalerBlockKind],
    st: &MappedSafeTensors,
    weights: &mut GpuWeights,
    x: &DeviceBuffer,
    h_buf: &DeviceBuffer,
    norm_buf: &DeviceBuffer,
    dw_buf: &DeviceBuffer,
    stats: &DeviceBuffer,
    t: usize,
    hh: usize,
    ww: usize,
    slab: usize,
    res_idx: &mut usize,
    tc_idx: &mut usize,
) -> Res<()> {
    let c = cfg.channels;
    let hw = hh * ww;
    let thw = t * hw;
    let frame_bytes = hw * c * 2;
    let radius = cfg.temporal_kernel / 2;
    let fast = gn_fast_mode(c, cfg.groups);
    for kind in kinds {
        match kind {
            UpscalerBlockKind::ResBlock => {
                let ri = *res_idx;
                gn_stats(x, stats, thw, c, cfg.groups, cfg.gn_eps)?;
                let w1 = weights.conv_weight(st, ri * 2, c)?;
                {
                    let rs = &weights.res_static[ri];
                    slabbed_gn_conv(
                        x,
                        stats,
                        &rs.in_norm_w,
                        &rs.in_norm_b,
                        w1,
                        &rs.in_conv_b,
                        None,
                        h_buf,
                        norm_buf,
                        t,
                        hh,
                        ww,
                        c,
                        c,
                        cfg.groups,
                        slab,
                        fast,
                    )?;
                }
                gn_stats(h_buf, stats, thw, c, cfg.groups, cfg.gn_eps)?;
                let w2 = weights.conv_weight(st, ri * 2 + 1, c)?;
                {
                    let rs = &weights.res_static[ri];
                    slabbed_gn_conv(
                        h_buf,
                        stats,
                        &rs.out_norm_w,
                        &rs.out_norm_b,
                        w2,
                        &rs.out_conv_b,
                        Some(x),
                        x,
                        norm_buf,
                        t,
                        hh,
                        ww,
                        c,
                        c,
                        cfg.groups,
                        slab,
                        fast,
                    )?;
                }
                *res_idx += 1;
            }
            UpscalerBlockKind::TemporalConv => {
                let ti = *tc_idx;
                let tc = &weights.tc_static[ti];
                gn_stats(x, stats, thw, c, cfg.groups, cfg.gn_eps)?;
                let mut t0 = 0usize;
                while t0 < t {
                    let sb = upscaler_slab_bounds(t0, slab, t, radius);
                    let n_in = sb.b - sb.a;
                    let n_out = sb.t1 - sb.t0;
                    let x_slab = ptr_at(x, sb.a * frame_bytes);
                    chk(
                        unsafe {
                            tela_lu_gn_apply(
                                x_slab,
                                stats.ptr,
                                tc.norm_w.ptr,
                                tc.norm_b.ptr,
                                norm_buf.ptr,
                                (n_in * hw * c) as i64,
                                c as i32,
                                cfg.groups as i32,
                                1,
                                fast,
                            )
                        },
                        "group_norm_apply",
                    )?;
                    chk(
                        unsafe {
                            tela_lu_temporal_dwconv(
                                norm_buf.ptr,
                                tc.dw_w.ptr,
                                tc.dw_b.ptr,
                                dw_buf.ptr,
                                n_in as i32,
                                n_out as i32,
                                sb.t_offset as i32,
                                hw as i64,
                                c as i32,
                                cfg.temporal_kernel as i32,
                            )
                        },
                        "temporal_dwconv",
                    )?;
                    let y_slab = ptr_at(h_buf, sb.t0 * frame_bytes);
                    chk(
                        unsafe {
                            tela_lu_dense_gemm(
                                dw_buf.ptr,
                                tc.pw_w.ptr,
                                tc.pw_b.ptr,
                                y_slab,
                                (n_out * hw) as i32,
                                c as i32,
                                c as i32,
                            )
                        },
                        "dense_gemm",
                    )?;
                    t0 += slab.max(1);
                }
                chk(
                    unsafe { tela_lu_add_inplace(x.ptr, h_buf.ptr, (thw * c) as i64) },
                    "add_inplace",
                )?;
                *tc_idx += 1;
            }
        }
    }
    Ok(())
}

/// Run the latent upscaler on the HIP device.
///
/// `video_latent` is in the engine's CT[hw] f32 layout (`24 * t * h1 * w1`).
/// The returned buffer has the same layout at `h2 x w2`. A same-size request
/// returns a copy of the input without opening the checkpoint or touching the
/// device, matching the reference fast path.
#[allow(clippy::too_many_arguments)]
pub fn upscale(
    checkpoint: &Path,
    video_latent: &[f32],
    t: usize,
    h1: usize,
    w1: usize,
    h2: usize,
    w2: usize,
    opts: &UpscaleExecOptions,
) -> Res<Vec<f32>> {
    if t == 0 || h1 == 0 || w1 == 0 || h2 == 0 || w2 == 0 {
        return Err("latent_upscaler::upscale: invalid latent shape".into());
    }
    let in_floats = LATENT_CHANNELS * t * h1 * w1;
    if video_latent.len() != in_floats {
        return Err("latent_upscaler::upscale: video_latent size mismatch".into());
    }
    if h2 == h1 && w2 == w1 {
        return Ok(video_latent.to_vec());
    }
    let (cfg, plan) = probe_and_plan(checkpoint, t, h1, w1, h2, w2, opts)?;
    let st = MappedSafeTensors::open(checkpoint)
        .map_err(|e| format!("latent_upscaler: cannot open {}: {e}", checkpoint.display()))?;
    let c = cfg.channels;
    let c_in = cfg.in_channels;
    let c_in_pad = cfg.c_in_padded();
    let slab = plan.slab.max(1);
    let scale = 0.5 * (w2 as f32 / w1 as f32 + h2 as f32 / h1 as f32);

    let mut weights = GpuWeights::load(&st, &cfg, scale, plan.resident)?;

    // Activation buffers (mirroring carve_activations).
    let hw1 = h1 * w1;
    let hw2 = h2 * w2;
    let max_hw = hw1.max(hw2);
    let radius = (cfg.temporal_kernel / 2).max(1);
    let eff_slab = t.min(slab);
    let halo_frames = t.min(eff_slab + 2 * radius);
    let mut x_buf = DeviceBuffer::new(t * max_hw * c * 2)?;
    let mut h_buf = DeviceBuffer::new(t * max_hw * c * 2)?;
    let norm_buf = DeviceBuffer::new(halo_frames * max_hw * c * 2)?;
    let dw_buf = DeviceBuffer::new(eff_slab * max_hw * c * 2)?;
    let stats = DeviceBuffer::new(cfg.groups * 8)?;

    // Input renorm scope.
    let in_bf16 = {
        let in_f32 = DeviceBuffer::upload(video_latent)?;
        let in_bf16 = DeviceBuffer::new(t * hw1 * c_in_pad * 2)?;
        chk(
            unsafe {
                tela_lu_renorm(
                    in_f32.ptr,
                    weights.latents_mean.ptr,
                    weights.latents_std.ptr,
                    in_bf16.ptr,
                    (t * hw1 * c_in_pad) as i64,
                    (t * hw1) as i64,
                    c_in as i32,
                    c_in_pad as i32,
                )
            },
            "renorm",
        )?;
        in_bf16
    };

    // conv_in slabbed.
    {
        let frame_in_bytes = hw1 * c_in_pad * 2;
        let frame_out_bytes = hw1 * c * 2;
        let mut t0 = 0usize;
        while t0 < t {
            let sb = upscaler_slab_bounds(t0, slab, t, 1);
            let n_in = sb.b - sb.a;
            let n_out = sb.t1 - sb.t0;
            let x_slab = ptr_at(&in_bf16, sb.a * frame_in_bytes);
            let out_slab = ptr_at(&x_buf, sb.t0 * frame_out_bytes);
            chk(
                unsafe {
                    tela_lu_conv3d(
                        x_slab,
                        weights.conv_in_w.ptr,
                        weights.conv_in_b.ptr,
                        std::ptr::null(),
                        out_slab,
                        n_out as i32,
                        n_in as i32,
                        h1 as i32,
                        w1 as i32,
                        c_in_pad as i32,
                        c as i32,
                        sb.pad_t as i32,
                    )
                },
                "conv_in",
            )?;
            t0 += slab;
        }
    }
    drop(in_bf16);

    let mut res_idx = 0usize;
    let mut tc_idx = 0usize;
    run_stage_blocks(
        &cfg,
        &cfg.in_blocks,
        &st,
        &mut weights,
        &x_buf,
        &h_buf,
        &norm_buf,
        &dw_buf,
        &stats,
        t,
        h1,
        w1,
        slab,
        &mut res_idx,
        &mut tc_idx,
    )?;

    // Bilinear resize into h_buf and swap.
    chk(
        unsafe {
            tela_lu_resize(
                x_buf.ptr, h_buf.ptr, t as i32, h1 as i32, w1 as i32, h2 as i32, w2 as i32,
                c as i32,
            )
        },
        "resize",
    )?;
    std::mem::swap(&mut x_buf, &mut h_buf);

    run_stage_blocks(
        &cfg,
        &cfg.out_blocks,
        &st,
        &mut weights,
        &x_buf,
        &h_buf,
        &norm_buf,
        &dw_buf,
        &stats,
        t,
        h2,
        w2,
        slab,
        &mut res_idx,
        &mut tc_idx,
    )?;

    // Final norm_out + conv_out + unrenorm.
    let thw2 = t * hw2;
    gn_stats(&x_buf, &stats, thw2, c, cfg.groups, cfg.gn_eps)?;
    let out_bf16 = DeviceBuffer::new(thw2 * c_in * 2)?;
    let out_f32 = DeviceBuffer::new(thw2 * c_in * 4)?;
    slabbed_gn_conv(
        &x_buf,
        &stats,
        &weights.norm_out_w,
        &weights.norm_out_b,
        weights.conv_out_w.ptr,
        &weights.conv_out_b,
        None,
        &out_bf16,
        &norm_buf,
        t,
        h2,
        w2,
        c,
        c_in,
        cfg.groups,
        slab,
        gn_fast_mode(c, cfg.groups),
    )?;
    chk(
        unsafe {
            tela_lu_unrenorm(
                out_bf16.ptr,
                weights.latents_mean.ptr,
                weights.latents_std.ptr,
                out_f32.ptr,
                (thw2 * c_in) as i64,
                thw2 as i64,
                c_in as i32,
            )
        },
        "unrenorm",
    )?;
    crate::try_device_wait()?;
    let mut out = vec![0f32; thw2 * c_in];
    out_f32.download(&mut out)?;
    Ok(out)
}

/// Convenience helper matching the reference `LatentUpscaler::upscale` entry
/// with explicit frame/size arguments for callers that already resolved the
/// target size.
#[allow(clippy::too_many_arguments)]
pub fn upscale_for_spec(
    checkpoint: &Path,
    spec: &tela_core::latent_upscaler::LatentUpscalerSpec,
    video_latent: &[f32],
    t: usize,
    h1: usize,
    w1: usize,
    src_width: usize,
    src_height: usize,
    opts: &UpscaleExecOptions,
) -> Res<Vec<f32>> {
    let (tw, th) = resolve_upscale_target_size(spec, src_width, src_height);
    if tw % 32 != 0 || th % 32 != 0 {
        return Err(format!(
            "latent_upscaler: target size {tw}x{th} must be multiples of 32"
        ));
    }
    upscale(checkpoint, video_latent, t, h1, w1, th / 16, tw / 16, opts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Map, Value};

    fn encode_f16_safetensors(tensors: &[(String, Vec<usize>, Vec<u16>)]) -> Vec<u8> {
        let mut header = Map::new();
        let mut payload = Vec::new();
        for (name, shape, values) in tensors {
            let start = payload.len();
            for v in values {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len();
            header.insert(
                name.clone(),
                json!({"dtype": "F16", "shape": shape, "data_offsets": [start, end]}),
            );
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut out = Vec::new();
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        out
    }

    fn f32_to_f16_bits(x: f32) -> u16 {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let frac = bits & 0x7fffff;
        if exp == 0xff {
            return if frac != 0 {
                sign | 0x7e00
            } else {
                sign | 0x7c00
            };
        }
        let e = exp - 127 + 15;
        if e >= 31 {
            return sign | 0x7c00;
        }
        if e >= 1 {
            let mut mant = frac >> 13;
            let rem = frac & 0x1fff;
            if rem > 0x1000 || (rem == 0x1000 && (mant & 1) == 1) {
                mant += 1;
            }
            let mut e = e;
            if mant == 0x400 {
                mant = 0;
                e += 1;
                if e >= 31 {
                    return sign | 0x7c00;
                }
            }
            return sign | ((e as u16) << 10) | mant as u16;
        }
        sign
    }

    fn synth(numel: usize, scale: f32) -> Vec<u16> {
        (0..numel)
            .map(|i| f32_to_f16_bits(((i as f32 * 0.37).sin()) * scale))
            .collect()
    }

    fn synthetic_checkpoint(channels: usize) -> Vec<u8> {
        let c = channels;
        let emb = 8;
        let mut t: Vec<(String, Vec<usize>, Vec<u16>)> = Vec::new();
        let mut add = |name: &str, shape: &[usize], scale: f32| {
            let n: usize = shape.iter().product();
            t.push((name.to_string(), shape.to_vec(), synth(n, scale)));
        };
        add("conv_in.weight", &[c, 24, 3, 3, 3], 0.04);
        add("conv_in.bias", &[c], 0.03);
        add("conv_out.weight", &[24, c, 3, 3, 3], 0.04);
        add("conv_out.bias", &[24], 0.03);
        add("norm_out.weight", &[c], 0.1);
        add("norm_out.bias", &[c], 0.05);
        add("embed.0.weight", &[emb, 1], 0.2);
        add("embed.0.bias", &[emb], 0.1);
        add("embed.2.weight", &[emb, emb], 0.1);
        add("embed.2.bias", &[emb], 0.1);
        for (stage, kinds) in [
            (
                "in_blocks",
                [UpscalerBlockKind::ResBlock, UpscalerBlockKind::TemporalConv],
            ),
            (
                "out_blocks",
                [UpscalerBlockKind::ResBlock, UpscalerBlockKind::TemporalConv],
            ),
        ] {
            for (idx, kind) in kinds.iter().enumerate() {
                let p = format!("{stage}.{idx}.");
                match kind {
                    UpscalerBlockKind::ResBlock => {
                        add(&format!("{p}in_layers.0.weight"), &[c], 0.1);
                        add(&format!("{p}in_layers.0.bias"), &[c], 0.05);
                        add(&format!("{p}in_layers.2.weight"), &[c, c, 3, 3, 3], 0.04);
                        add(&format!("{p}in_layers.2.bias"), &[c], 0.03);
                        add(&format!("{p}emb_layers.1.weight"), &[2 * c, emb], 0.1);
                        add(&format!("{p}emb_layers.1.bias"), &[2 * c], 0.05);
                        add(&format!("{p}out_norm.weight"), &[c], 0.1);
                        add(&format!("{p}out_norm.bias"), &[c], 0.05);
                        add(&format!("{p}out_layers.2.weight"), &[c, c, 3, 3, 3], 0.04);
                        add(&format!("{p}out_layers.2.bias"), &[c], 0.03);
                    }
                    UpscalerBlockKind::TemporalConv => {
                        add(&format!("{p}norm.weight"), &[c], 0.1);
                        add(&format!("{p}norm.bias"), &[c], 0.05);
                        add(&format!("{p}dwconv.weight"), &[c, 1, 3, 1, 1], 0.2);
                        add(&format!("{p}dwconv.bias"), &[c], 0.05);
                        add(&format!("{p}pwconv.weight"), &[c, c, 1, 1, 1], 0.05);
                        add(&format!("{p}pwconv.bias"), &[c], 0.03);
                    }
                }
            }
        }
        encode_f16_safetensors(&t)
    }

    fn temp_checkpoint(tag: &str, bytes: &[u8]) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "tela_lu_{tag}_{}.safetensors",
            getrandom::u64().unwrap()
        ));
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn probe_and_plan_selects_memory_tiers() {
        let bytes = synthetic_checkpoint(32);
        let path = temp_checkpoint("plan", &bytes);
        let base = UpscaleExecOptions {
            avail_no_evict_bytes: None,
            avail_after_park_bytes: None,
            force_slab: 0,
            force_resident: None,
        };
        let cfg = probe_path(&path).unwrap();
        assert_eq!(cfg.channels, 32);
        assert_eq!(cfg.temporal_kernel, 3);

        // Huge budget -> resident with default slab.
        let (_, p) = probe_and_plan(
            &path,
            2,
            2,
            2,
            4,
            4,
            &UpscaleExecOptions {
                avail_no_evict_bytes: Some(usize::MAX / 4),
                avail_after_park_bytes: Some(usize::MAX / 4),
                ..base.clone()
            },
        )
        .unwrap();
        assert!(p.resident && p.slab == 16 && !p.needs_park);
        assert_eq!(p.weight_bytes, cfg.resident_weight_bytes);

        // Force streaming and a small slab.
        let (_, p) = probe_and_plan(
            &path,
            2,
            2,
            2,
            4,
            4,
            &UpscaleExecOptions {
                avail_no_evict_bytes: Some(usize::MAX / 4),
                avail_after_park_bytes: Some(usize::MAX / 4),
                force_slab: 1,
                force_resident: Some(false),
            },
        )
        .unwrap();
        assert!(!p.resident && p.slab == 1);
        assert_eq!(p.weight_bytes, cfg.stream_weight_bytes);
        assert_eq!(
            p.activation_bytes,
            upscaler_activation_bytes(&cfg, 2, 2, 2, 4, 4, 1)
        );

        // Tight budgets fall through the planner tiers without device calls.
        let (_, p) = probe_and_plan(
            &path,
            12,
            2,
            2,
            4,
            4,
            &UpscaleExecOptions {
                avail_no_evict_bytes: Some(0),
                avail_after_park_bytes: Some(0),
                ..base.clone()
            },
        )
        .unwrap();
        assert!(!p.resident && p.needs_park && p.slab == 1);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn upscale_validates_shapes_before_device_work() {
        let opts = UpscaleExecOptions::default();
        let input = vec![0.25f32; 24 * 2 * 2 * 2];
        // Same spatial size returns a copy without opening the checkpoint.
        let same = upscale(
            Path::new("does-not-exist.safetensors"),
            &input,
            2,
            2,
            2,
            2,
            2,
            &opts,
        )
        .unwrap();
        assert_eq!(same, input);

        // Size mismatch is rejected before the checkpoint is touched.
        let e = upscale(
            Path::new("does-not-exist.safetensors"),
            &input[..input.len() - 1],
            2,
            2,
            2,
            4,
            4,
            &opts,
        )
        .unwrap_err();
        assert!(e.contains("video_latent size mismatch"), "{e}");

        // Invalid dimensions are rejected.
        assert!(upscale(
            Path::new("does-not-exist.safetensors"),
            &input,
            0,
            2,
            2,
            4,
            4,
            &opts
        )
        .is_err());

        // Missing checkpoint surfaces a readable error from probe.
        let e = upscale(
            Path::new("does-not-exist.safetensors"),
            &input,
            2,
            2,
            2,
            4,
            4,
            &opts,
        )
        .unwrap_err();
        assert!(e.contains("latent_upscaler"), "{e}");
    }

    #[test]
    fn host_helpers_read_f16_tensors() {
        let bytes = synthetic_checkpoint(32);
        let path = temp_checkpoint("host", &bytes);
        let st = MappedSafeTensors::open(&path).unwrap();
        let cfg = probe_path(&path).unwrap();
        let e_tilde = compute_scale_embedding(&st, &cfg, 1.5).unwrap();
        assert_eq!(e_tilde.len(), 8);
        assert!(e_tilde.iter().all(|v| v.is_finite()));
        let (w, b) = fold_adagn(&st, "in_blocks.0.", &e_tilde, cfg.channels).unwrap();
        assert_eq!(w.len(), cfg.channels);
        assert_eq!(b.len(), cfg.channels);
        assert!(w.iter().chain(b.iter()).all(|v| v.is_finite()));
        // Raw F16 tensor bytes decode through f32_any and transpose to bf16.
        let raw = read_f32(&st, "conv_in.weight").unwrap();
        assert_eq!(raw.len(), 32 * 24 * 27);
        let bits = transpose_conv3d_weight_to_bf16(&raw, 32, 24, 32, 3);
        assert_eq!(bits.len(), 3 * 32 * 9 * 32);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn prepare_three_stage_modes_build_grids_targets_and_errors() {
        use crate::video_generation::prepare_latent_stage;
        use tela_core::latent_upscaler::{parse_latent_upscaler_spec, LatentUpscalerSpec};
        use tela_core::video::Geometry;
        let bytes = synthetic_checkpoint(32);
        let path = temp_checkpoint("prepare", &bytes);
        let g = Geometry::new(256, 160, 24).unwrap();
        let spec = |suffix: &str| {
            parse_latent_upscaler_spec(&format!("{}{suffix}", path.display())).unwrap()
        };

        // Split mode: default 6+2 auto ladder, early stop after six steps,
        // stage 2 covers the remaining two steps on the 2x lattice.
        let split =
            prepare_latent_stage(&spec(":6+2"), &path, None, &[], 8, [6., 3.], g, false).unwrap();
        assert_eq!(split.stage1_grid.len(), 6);
        assert!(split.early_stop);
        assert_eq!(split.stage2_grid.len(), 2);
        assert_eq!(split.total_steps, 8);
        assert_eq!((split.g2.width, split.g2.height), (512, 320));
        assert_eq!(split.stage1_grid[0].video, 1.0);
        assert_eq!(split.stage2_grid.last().unwrap().next, 0.0);
        assert_eq!(split.stage1_grid[5].next, split.stage2_grid[0].video);

        // Explicit split sigma replaces the automatic boundary.
        let explicit_plan = prepare_latent_stage(
            &spec(":6+2:split=0.01"),
            &path,
            None,
            &[],
            8,
            [6., 3.],
            g,
            false,
        )
        .unwrap();
        assert!((explicit_plan.plan.split_sigma - 0.01).abs() < 1e-6);
        assert_eq!(explicit_plan.stage1_grid.len(), 6);
        assert!((explicit_plan.stage1_grid[5].next - 0.01).abs() < 1e-6);
        assert!((explicit_plan.stage2_grid[0].video - 0.01).abs() < 1e-6);
        assert_eq!(explicit_plan.total_steps, 8);

        // Explicit knots supply the full ladder; S1 still defines the stop.
        let knots = [1.0f32, 0.8, 0.4, 0.0];
        let explicit_knots = prepare_latent_stage(
            &spec(":2+1"),
            &path,
            Some(&knots),
            &[],
            0,
            [6., 3.],
            g,
            false,
        )
        .unwrap();
        assert_eq!(explicit_knots.stage1_grid.len(), 2);
        assert!(explicit_knots.early_stop);
        assert_eq!(explicit_knots.stage2_grid.len(), 1);
        assert_eq!(explicit_knots.total_steps, 3);

        // Refine mode: full base schedule, then a denoise ladder.
        let refine = prepare_latent_stage(
            &spec(":denoise=0.5"),
            &path,
            None,
            &[],
            4,
            [6., 3.],
            g,
            false,
        )
        .unwrap();
        assert!(!refine.early_stop);
        assert_eq!(refine.stage1_grid.len(), 4);
        assert_eq!(refine.stage2_grid.len(), 4);
        assert_eq!(refine.total_steps, 8);
        assert_eq!((refine.g2.width, refine.g2.height), (512, 320));
        assert_eq!(refine.stage1_grid.last().unwrap().next, 0.0);
        assert_eq!(refine.stage2_grid.last().unwrap().next, 0.0);

        // Upscale-only mode: one full sampling stage and no stage 2 grid.
        let only =
            prepare_latent_stage(&spec(""), &path, None, &[], 5, [6., 3.], g, false).unwrap();
        assert!(!only.early_stop);
        assert_eq!(only.stage1_grid.len(), 5);
        assert!(only.stage2_grid.is_empty());
        assert_eq!(only.total_steps, 5);
        assert_eq!((only.g2.width, only.g2.height), (512, 320));

        // Explicit target size is validated without changing frame geometry.
        let sized = prepare_latent_stage(
            &spec(":size=384x256"),
            &path,
            None,
            &[],
            4,
            [6., 3.],
            g,
            false,
        )
        .unwrap();
        assert_eq!((sized.g2.width, sized.g2.height), (384, 256));

        // Errors stay device-free.
        let inactive = prepare_latent_stage(
            &LatentUpscalerSpec::default(),
            &path,
            None,
            &[],
            4,
            [6., 3.],
            g,
            false,
        );
        assert!(inactive.unwrap_err().to_string().contains("inactive"));
        let bad_shift = prepare_latent_stage(&spec(":x1"), &path, None, &[], 4, [0., 3.], g, false);
        assert!(bad_shift
            .unwrap_err()
            .to_string()
            .contains("shift must be positive finite"));
        let missing = prepare_latent_stage(
            &parse_latent_upscaler_spec("missing.safetensors:6+2").unwrap(),
            Path::new("missing.safetensors"),
            None,
            &[],
            8,
            [6., 3.],
            g,
            false,
        )
        .unwrap_err()
        .to_string();
        assert!(missing.contains("latent_upscaler"), "{missing}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn upscale_for_spec_resolves_targets_before_device_work() {
        let opts = UpscaleExecOptions::default();
        let input = vec![0.25f32; 24 * 2 * 4 * 4];
        let same =
            tela_core::latent_upscaler::parse_latent_upscaler_spec("does-not-exist.safetensors:x1")
                .unwrap();
        let out = upscale_for_spec(
            Path::new("does-not-exist.safetensors"),
            &same,
            &input,
            2,
            4,
            4,
            64,
            64,
            &opts,
        )
        .unwrap();
        assert_eq!(out, input);

        let mut unaligned = same.clone();
        unaligned.width = 48;
        unaligned.height = 64;
        let err = upscale_for_spec(
            Path::new("does-not-exist.safetensors"),
            &unaligned,
            &input,
            2,
            4,
            4,
            64,
            64,
            &opts,
        )
        .unwrap_err();
        assert!(err.contains("multiples of 32"), "{err}");

        let doubled =
            tela_core::latent_upscaler::parse_latent_upscaler_spec("does-not-exist.safetensors")
                .unwrap();
        let err = upscale_for_spec(
            Path::new("does-not-exist.safetensors"),
            &doubled,
            &input,
            2,
            4,
            4,
            64,
            64,
            &opts,
        )
        .unwrap_err();
        assert!(err.contains("latent_upscaler"), "{err}");
    }
}
