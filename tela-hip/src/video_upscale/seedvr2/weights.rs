//! Host-side weight decoding and device packing for SeedVR2 DiT and EMA VAE.
//!
//! Mirrors the reference layouts:
//! * DiT blocks: one aligned arena per block (`seedvr2::plan::layout_block`).
//! * EMA VAE convolutions: GEMM-friendly BF16 layout `[co, kt, kh, kw, ci]`
//!   (1x1 convs are naturally `[co, ci]`) plus F32 bias.

use std::ffi::c_void;

use tela_core::safetensors::{f16_to_f32, Dtype, MappedSafeTensors};
use tela_core::video_upscale::seedvr2::{
    bf16_u16, layout_block, pixel_3d_rope_freqs, ArchConfig, BlockLayout, BranchOffsets, MlpKind,
    RopeKind, WeightFormat, K_VAE_GROUPS, K_VAE_SCALE,
};

use super::ffi::*;
use crate::DeviceBuffer;

fn meta<'a>(
    st: &'a MappedSafeTensors,
    name: &str,
) -> Result<&'a tela_core::safetensors::TensorMeta, String> {
    st.meta(name)
        .map_err(|e| format!("SeedVR2 tensor {name}: {e}"))
}

pub fn read_bf16_u16(st: &MappedSafeTensors, name: &str) -> Result<Vec<u16>, String> {
    let m = meta(st, name)?;
    let raw = st.bytes(name).map_err(|e| format!("{name}: {e}"))?;
    if raw.len() != m.numel().saturating_mul(m.dtype.size()) {
        return Err(format!(
            "{name}: tensor byte length does not match shape/dtype"
        ));
    }
    match m.dtype {
        Dtype::BF16 => Ok(raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()),
        Dtype::F32 => Ok(raw
            .chunks_exact(4)
            .map(|c| bf16_u16(f32::from_le_bytes(c.try_into().unwrap())))
            .collect()),
        Dtype::F16 => Ok(raw
            .chunks_exact(2)
            .map(|c| bf16_u16(f16_to_f32(u16::from_le_bytes([c[0], c[1]]))))
            .collect()),
        other => Err(format!("{name}: expected float tensor, got {other:?}")),
    }
}

pub fn read_f32(st: &MappedSafeTensors, name: &str) -> Result<Vec<f32>, String> {
    st.f32_any(name)
        .map_err(|e| format!("SeedVR2 tensor {name}: {e}"))
}

fn read_i8_bytes<'a>(st: &'a MappedSafeTensors, name: &str) -> Result<&'a [u8], String> {
    let m = meta(st, name)?;
    if m.dtype != Dtype::I8 {
        return Err(format!("{name}: expected I8, got {:?}", m.dtype));
    }
    let raw = st.bytes(name).map_err(|e| format!("{name}: {e}"))?;
    if raw.len() != m.numel() {
        return Err(format!("{name}: I8 byte length mismatch"));
    }
    Ok(raw)
}

fn read_scale_rows(st: &MappedSafeTensors, name: &str, rows: usize) -> Result<Vec<f32>, String> {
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

fn upload_bf16_u16(v: &[u16], what: &str) -> Result<DeviceBuffer, String> {
    let bytes = bytemuck::cast_slice(v);
    let b = DeviceBuffer::new(bytes.len())
        .map_err(|e| format!("SeedVR2 {what} allocation ({} bytes): {e}", bytes.len()))?;
    b.write_at(0, bytes)
        .map_err(|e| format!("SeedVR2 {what} upload: {e}"))?;
    Ok(b)
}

fn upload_f32(v: &[f32], what: &str) -> Result<DeviceBuffer, String> {
    let bytes = bytemuck::cast_slice(v);
    let b = DeviceBuffer::new(bytes.len())
        .map_err(|e| format!("SeedVR2 {what} allocation ({} bytes): {e}", bytes.len()))?;
    b.write_at(0, bytes)
        .map_err(|e| format!("SeedVR2 {what} upload: {e}"))?;
    Ok(b)
}

#[inline]
fn chk(rc: i32, what: &str) -> Result<(), String> {
    if rc == 0 {
        Ok(())
    } else {
        Err(format!(
            "SeedVR2 kernel {what} failed: {}",
            crate::hip_error(rc)
        ))
    }
}

#[inline]
fn p_add(p: *mut c_void, byte_off: usize) -> *mut c_void {
    unsafe { p.cast::<u8>().add(byte_off).cast() }
}

// ---------------------------------------------------------------------------
// DiT fixed weights
// ---------------------------------------------------------------------------
pub struct DitFixedW {
    pub pos_cond: DeviceBuffer,
    pub neg_cond: DeviceBuffer,
    pub vid_in_w: DeviceBuffer,
    pub vid_in_b: DeviceBuffer,
    pub txt_in_w: DeviceBuffer,
    pub txt_in_b: DeviceBuffer,
    pub emb_in_w: DeviceBuffer,
    pub emb_in_b: DeviceBuffer,
    pub emb_hid_w: DeviceBuffer,
    pub emb_hid_b: DeviceBuffer,
    pub emb_out_w: DeviceBuffer,
    pub emb_out_b: DeviceBuffer,
    pub vid_out_w: DeviceBuffer,
    pub vid_out_b: DeviceBuffer,
    pub vid_out_norm: Option<DeviceBuffer>,
    pub vid_out_shift: Option<DeviceBuffer>,
    pub vid_out_scale: Option<DeviceBuffer>,
    pub ones: DeviceBuffer,
    pub freqs: DeviceBuffer,
}

impl DitFixedW {
    pub fn load(st: &MappedSafeTensors, arch: &ArchConfig) -> Result<Self, String> {
        let pfx = &arch.prefix;
        let p = |n: &str| format!("{pfx}{n}");
        let up = |name: &str, what: &str| -> Result<DeviceBuffer, String> {
            let v = read_bf16_u16(st, name)?;
            upload_bf16_u16(&v, what)
        };
        let pos_cond = up(&p("positive_conditioning"), "positive_conditioning")?;
        let neg_cond = up(&p("negative_conditioning"), "negative_conditioning")?;
        let vid_in_w = up(&p("vid_in.proj.weight"), "vid_in.weight")?;
        let vid_in_b = up(&p("vid_in.proj.bias"), "vid_in.bias")?;
        let txt_in_w = up(&p("txt_in.weight"), "txt_in.weight")?;
        let txt_in_b = up(&p("txt_in.bias"), "txt_in.bias")?;
        let emb_in_w = up(&p("emb_in.proj_in.weight"), "emb_in.proj_in.weight")?;
        let emb_in_b = up(&p("emb_in.proj_in.bias"), "emb_in.proj_in.bias")?;
        let emb_hid_w = up(&p("emb_in.proj_hid.weight"), "emb_in.proj_hid.weight")?;
        let emb_hid_b = up(&p("emb_in.proj_hid.bias"), "emb_in.proj_hid.bias")?;
        let emb_out_w = up(&p("emb_in.proj_out.weight"), "emb_in.proj_out.weight")?;
        let emb_out_b = up(&p("emb_in.proj_out.bias"), "emb_in.proj_out.bias")?;
        let vid_out_w = up(&p("vid_out.proj.weight"), "vid_out.proj.weight")?;
        let vid_out_b = up(&p("vid_out.proj.bias"), "vid_out.proj.bias")?;
        let (vid_out_norm, vid_out_shift, vid_out_scale) = if arch.has_vid_out_norm {
            (
                Some(up(&p("vid_out_norm.weight"), "vid_out_norm.weight")?),
                Some(up(&p("vid_out_ada.out_shift"), "vid_out_ada.out_shift")?),
                Some(up(&p("vid_out_ada.out_scale"), "vid_out_ada.out_scale")?),
            )
        } else {
            (None, None, None)
        };
        let ones: Vec<u16> = vec![bf16_u16(1.0); arch.dim as usize];
        let ones = upload_bf16_u16(&ones, "ones")?;
        let freqs = if arch.rope_kind == RopeKind::Pixel3d {
            pixel_3d_rope_freqs(arch.rope_freqs_per_axis as usize)
        } else {
            read_f32(st, &p("blocks.0.attn.rope.rope.freqs"))?
        };
        let freqs = upload_f32(&freqs, "rope_freqs")?;
        Ok(Self {
            pos_cond,
            neg_cond,
            vid_in_w,
            vid_in_b,
            txt_in_w,
            txt_in_b,
            emb_in_w,
            emb_in_b,
            emb_hid_w,
            emb_hid_b,
            emb_out_w,
            emb_out_b,
            vid_out_w,
            vid_out_b,
            vid_out_norm,
            vid_out_shift,
            vid_out_scale,
            ones,
            freqs,
        })
    }
}

// ---------------------------------------------------------------------------
// DiT block arena loader
// ---------------------------------------------------------------------------
pub struct QuantScratch {
    pub w_bf16: DeviceBuffer,
    pub q: DeviceBuffer,
    pub sx: DeviceBuffer,
}

impl QuantScratch {
    pub fn new(max_elems: usize, max_rows: usize) -> Result<Self, String> {
        let w_bf16 = DeviceBuffer::new(max_elems * 2)
            .map_err(|e| format!("SeedVR2 OTF weight staging allocation: {e}"))?;
        let q = DeviceBuffer::new(max_elems)
            .map_err(|e| format!("SeedVR2 OTF quant allocation: {e}"))?;
        let sx = DeviceBuffer::new(max_rows * 4)
            .map_err(|e| format!("SeedVR2 OTF scale allocation: {e}"))?;
        Ok(Self { w_bf16, q, sx })
    }
}

fn write_small_bf16(
    st: &MappedSafeTensors,
    dst: &DeviceBuffer,
    off: u64,
    key: &str,
    elems: usize,
) -> Result<(), String> {
    let v = read_bf16_u16(st, key)?;
    if v.len() != elems {
        return Err(format!("{key}: expected {elems} values, got {}", v.len()));
    }
    dst.write_at(off as usize, bytemuck::cast_slice(&v))
        .map_err(|e| format!("SeedVR2 write {key}: {e}"))
}

#[allow(clippy::too_many_arguments)]
fn write_linear(
    st: &MappedSafeTensors,
    dst: &DeviceBuffer,
    stem: &str,
    w_off: u64,
    sc_off: u64,
    rows: usize,
    cols: usize,
    fmt: WeightFormat,
    otf: bool,
    temp: Option<&QuantScratch>,
) -> Result<(), String> {
    match fmt {
        WeightFormat::Bf16 => {
            let v = read_bf16_u16(st, &format!("{stem}.weight"))?;
            if v.len() != rows * cols {
                return Err(format!(
                    "{stem}.weight: expected {} values, got {}",
                    rows * cols,
                    v.len()
                ));
            }
            dst.write_at(w_off as usize, bytemuck::cast_slice(&v))
                .map_err(|e| format!("SeedVR2 write {stem}.weight: {e}"))
        }
        WeightFormat::Int8 => {
            if otf {
                let temp =
                    temp.ok_or_else(|| "seedvr2: missing OTF scratch buffers".to_string())?;
                let v = read_bf16_u16(st, &format!("{stem}.weight"))?;
                if v.len() != rows * cols {
                    return Err(format!(
                        "{stem}.weight: expected {} values, got {}",
                        rows * cols,
                        v.len()
                    ));
                }
                if cols % 256 != 0 {
                    return Err(format!(
                        "{stem}: on-the-fly INT8 requires cols ({cols}) divisible by 256"
                    ));
                }
                temp.w_bf16
                    .write_at(0, bytemuck::cast_slice(&v))
                    .map_err(|e| format!("SeedVR2 OTF upload {stem}: {e}"))?;
                unsafe {
                    chk(
                        relay_convrot_quant_bf16(
                            temp.w_bf16.ptr,
                            rows as i32,
                            cols as i32,
                            0,
                            temp.q.ptr,
                            temp.sx.ptr,
                        ),
                        "convrot_quant_bf16(weight)",
                    )?;
                    chk(
                        relay_copy_bytes(
                            p_add(dst.ptr, w_off as usize),
                            temp.q.ptr,
                            (rows * cols) as i64,
                        ),
                        "copy int8 weight",
                    )?;
                    chk(
                        relay_copy_bytes(
                            p_add(dst.ptr, sc_off as usize),
                            temp.sx.ptr,
                            (rows * 4) as i64,
                        ),
                        "copy weight scales",
                    )?;
                }
                Ok(())
            } else {
                let raw = read_i8_bytes(st, &format!("{stem}.weight"))?;
                if raw.len() != rows * cols {
                    return Err(format!(
                        "{stem}.weight: expected {} I8 bytes, got {}",
                        rows * cols,
                        raw.len()
                    ));
                }
                dst.write_at(w_off as usize, raw)
                    .map_err(|e| format!("SeedVR2 write {stem}.weight: {e}"))?;
                let scales = read_scale_rows(st, &format!("{stem}.weight_scale"), rows)?;
                dst.write_at(sc_off as usize, bytemuck::cast_slice(&scales))
                    .map_err(|e| format!("SeedVR2 write {stem}.weight_scale: {e}"))
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_branch(
    st: &MappedSafeTensors,
    dst: &DeviceBuffer,
    arch: &ArchConfig,
    bp: &str,
    branch: &str,
    skip_mlp: bool,
    off: &BranchOffsets,
    fmt: WeightFormat,
    otf: bool,
    temp: Option<&QuantScratch>,
) -> Result<(), String> {
    let d = arch.dim as usize;
    let hd = arch.head_dim as usize;
    let h = arch.mlp_hidden as usize;
    let ada = format!("{bp}ada.{branch}.");
    for (key, rel, elems) in [
        ("attn_shift", off.attn_shift, d),
        ("attn_scale", off.attn_scale, d),
        ("attn_gate", off.attn_gate, d),
        ("mlp_shift", off.mlp_shift, d),
        ("mlp_scale", off.mlp_scale, d),
        ("mlp_gate", off.mlp_gate, d),
    ] {
        write_small_bf16(st, dst, rel, &format!("{ada}{key}"), elems)?;
    }
    write_small_bf16(
        st,
        dst,
        off.norm_q,
        &format!("{bp}attn.norm_q.{branch}.weight"),
        hd,
    )?;
    write_small_bf16(
        st,
        dst,
        off.norm_k,
        &format!("{bp}attn.norm_k.{branch}.weight"),
        hd,
    )?;
    write_small_bf16(
        st,
        dst,
        off.out_bias,
        &format!("{bp}attn.proj_out.{branch}.bias"),
        d,
    )?;
    if !skip_mlp && off.has_mlp_bias {
        write_small_bf16(
            st,
            dst,
            off.fc1_bias,
            &format!("{bp}mlp.{branch}.proj_in.bias"),
            h,
        )?;
        write_small_bf16(
            st,
            dst,
            off.fc2_bias,
            &format!("{bp}mlp.{branch}.proj_out.bias"),
            d,
        )?;
    }
    write_linear(
        st,
        dst,
        &format!("{bp}attn.proj_qkv.{branch}"),
        off.qkv_w,
        off.qkv_scale,
        3 * d,
        d,
        fmt,
        otf,
        temp,
    )?;
    write_linear(
        st,
        dst,
        &format!("{bp}attn.proj_out.{branch}"),
        off.out_w,
        off.out_scale,
        d,
        d,
        fmt,
        otf,
        temp,
    )?;
    if skip_mlp {
        return Ok(());
    }
    let mp = format!("{bp}mlp.{branch}.");
    let w_elem: u64 = if fmt == WeightFormat::Int8 { 1 } else { 2 };
    if arch.mlp_kind == MlpKind::Swiglu {
        let half = (h as u64) * (d as u64);
        write_linear(
            st,
            dst,
            &format!("{mp}proj_in_gate"),
            off.fc1_w,
            off.fc1_scale,
            h,
            d,
            fmt,
            otf,
            temp,
        )?;
        write_linear(
            st,
            dst,
            &format!("{mp}proj_in"),
            off.fc1_w + half * w_elem,
            off.fc1_scale + (h as u64) * 4,
            h,
            d,
            fmt,
            otf,
            temp,
        )?;
    } else {
        write_linear(
            st,
            dst,
            &format!("{mp}proj_in"),
            off.fc1_w,
            off.fc1_scale,
            h,
            d,
            fmt,
            otf,
            temp,
        )?;
    }
    write_linear(
        st,
        dst,
        &format!("{mp}proj_out"),
        off.fc2_w,
        off.fc2_scale,
        d,
        h,
        fmt,
        otf,
        temp,
    )?;
    Ok(())
}

/// Pack one DiT block into an arena buffer sized `layout.bytes`.
#[allow(clippy::too_many_arguments)]
pub fn load_block_into(
    st: &MappedSafeTensors,
    arch: &ArchConfig,
    fmt: WeightFormat,
    otf: bool,
    block_idx: i32,
    layout: &BlockLayout,
    dst: &DeviceBuffer,
    temp: Option<&QuantScratch>,
) -> Result<(), String> {
    if (dst.bytes as u64) < layout.bytes {
        return Err(format!(
            "seedvr2: block arena too small ({} < {} bytes)",
            dst.bytes, layout.bytes
        ));
    }
    let bp = format!("{}blocks.{}.", arch.prefix, block_idx);
    if layout.shared {
        write_branch(
            st,
            dst,
            arch,
            &bp,
            "all",
            false,
            &layout.vid,
            fmt,
            otf,
            temp,
        )?;
    } else {
        write_branch(
            st,
            dst,
            arch,
            &bp,
            "vid",
            false,
            &layout.vid,
            fmt,
            otf,
            temp,
        )?;
        write_branch(
            st,
            dst,
            arch,
            &bp,
            "txt",
            layout.last_vid_only,
            &layout.txt,
            fmt,
            otf,
            temp,
        )?;
    }
    Ok(())
}

pub fn block_layouts(arch: &ArchConfig, fmt: WeightFormat) -> Vec<BlockLayout> {
    (0..arch.depth)
        .map(|i| layout_block(arch, fmt, i))
        .collect()
}

// ---------------------------------------------------------------------------
// EMA VAE weights
// ---------------------------------------------------------------------------
pub struct VaeConvW {
    pub c_out: i32,
    pub c_in: i32,
    pub kt: i32,
    pub kh: i32,
    pub kw: i32,
    pub im2col_layout: bool,
    pub w: DeviceBuffer,
    pub b: DeviceBuffer,
}

/// Pack a safetensors conv weight `[c_out, c_in, kt, kh, kw]` (F32) into the
/// im2col GEMM layout `[c_out, kt, kh, kw, c_in]` (BF16), matching the K order
/// `[dt, kh, kw, ci]` emitted by `seedvr2_im2col_3d`. 1x1 kernels stay `[co, ci]`.
pub fn pack_conv_weight_bf16(
    src: &[f32],
    c_out: usize,
    c_in: usize,
    kt: usize,
    kh: usize,
    kw: usize,
) -> Result<Vec<u16>, String> {
    let elems = c_out * c_in * kt * kh * kw;
    if src.len() != elems {
        return Err(format!(
            "pack_conv_weight_bf16: expected {elems} values, got {}",
            src.len()
        ));
    }
    let mut dst = vec![0u16; elems];
    if kt == 1 && kh == 1 && kw == 1 {
        for (d, s) in dst.iter_mut().zip(src.iter()) {
            *d = bf16_u16(*s);
        }
        return Ok(dst);
    }
    for co in 0..c_out {
        for ci in 0..c_in {
            for dt in 0..kt {
                for dh in 0..kh {
                    for dw in 0..kw {
                        let s = (((co * c_in + ci) * kt + dt) * kh + dh) * kw + dw;
                        let d = (((co * kt + dt) * kh + dh) * kw + dw) * c_in + ci;
                        dst[d] = bf16_u16(src[s]);
                    }
                }
            }
        }
    }
    Ok(dst)
}

/// Read and pack one VAE conv weight straight from safetensors.
///
/// Accepts the 5D PyTorch conv layout `[c_out, c_in, kt, kh, kw]` and, for
/// 1x1x1 projections (the mid-block attention `to_q/to_k/to_v/to_out.0`
/// Linears), the real EMA VAE's 2D `[c_out, c_in]` layout. Both flatten to the
/// same row-major `[c_out, c_in]` stream, matching the reference loader's
/// element-count reads (`vae_weights.cpp`).
#[allow(clippy::too_many_arguments)]
pub fn read_conv_weight_bf16(
    st: &MappedSafeTensors,
    prefix: &str,
    c_out: usize,
    c_in: usize,
    kt: usize,
    kh: usize,
    kw: usize,
) -> Result<Vec<u16>, String> {
    let key = format!("{prefix}.weight");
    let m = meta(st, &key)?;
    let expected_5d = [c_out, c_in, kt, kh, kw];
    let is_1x1x1 = kt == 1 && kh == 1 && kw == 1;
    if m.shape != expected_5d && !(is_1x1x1 && m.shape == [c_out, c_in]) {
        let alt = if is_1x1x1 {
            format!(" or [{c_out}, {c_in}]")
        } else {
            String::new()
        };
        return Err(format!(
            "{key}: expected shape {expected_5d:?}{alt}, got {:?}",
            m.shape
        ));
    }
    let src = read_f32(st, &key)?;
    pack_conv_weight_bf16(&src, c_out, c_in, kt, kh, kw).map_err(|e| format!("{key}: {e}"))
}

impl VaeConvW {
    #[allow(clippy::too_many_arguments)]
    fn load(
        st: &MappedSafeTensors,
        prefix: &str,
        c_out: i32,
        c_in: i32,
        kt: i32,
        kh: i32,
        kw: i32,
        im2col_layout: bool,
    ) -> Result<Self, String> {
        let co = c_out as usize;
        let dst = read_conv_weight_bf16(
            st,
            prefix,
            co,
            c_in as usize,
            kt as usize,
            kh as usize,
            kw as usize,
        )?;
        let w = upload_bf16_u16(&dst, &format!("{prefix}.weight"))?;
        let bias = read_f32(st, &format!("{prefix}.bias"))?;
        if bias.len() != co {
            return Err(format!(
                "{prefix}.bias: expected {co} values, got {}",
                bias.len()
            ));
        }
        let b = upload_f32(&bias, &format!("{prefix}.bias"))?;
        Ok(Self {
            c_out,
            c_in,
            kt,
            kh,
            kw,
            im2col_layout,
            w,
            b,
        })
    }
}

pub struct VaeNormW {
    pub channels: i32,
    pub w: DeviceBuffer,
    pub b: DeviceBuffer,
}

impl VaeNormW {
    fn load(st: &MappedSafeTensors, prefix: &str, channels: i32) -> Result<Self, String> {
        let c = channels as usize;
        let wv = read_f32(st, &format!("{prefix}.weight"))?;
        let bv = read_f32(st, &format!("{prefix}.bias"))?;
        if wv.len() != c || bv.len() != c {
            return Err(format!(
                "{prefix}: norm weight/bias size mismatch (expected {c})"
            ));
        }
        Ok(Self {
            channels,
            w: upload_f32(&wv, &format!("{prefix}.weight"))?,
            b: upload_f32(&bv, &format!("{prefix}.bias"))?,
        })
    }
}

pub struct VaeResnetW {
    pub has_shortcut: bool,
    pub norm1: VaeNormW,
    pub conv1: VaeConvW,
    pub norm2: VaeNormW,
    pub conv2: VaeConvW,
    pub shortcut: Option<VaeConvW>,
}

impl VaeResnetW {
    fn load(st: &MappedSafeTensors, prefix: &str, c_in: i32, c_out: i32) -> Result<Self, String> {
        let norm1 = VaeNormW::load(st, &format!("{prefix}.norm1"), c_in)?;
        let conv1 = VaeConvW::load(st, &format!("{prefix}.conv1"), c_out, c_in, 3, 3, 3, false)?;
        let norm2 = VaeNormW::load(st, &format!("{prefix}.norm2"), c_out)?;
        let conv2 = VaeConvW::load(st, &format!("{prefix}.conv2"), c_out, c_out, 3, 3, 3, false)?;
        let has_shortcut = c_in != c_out;
        let shortcut = if has_shortcut {
            Some(VaeConvW::load(
                st,
                &format!("{prefix}.conv_shortcut"),
                c_out,
                c_in,
                1,
                1,
                1,
                false,
            )?)
        } else {
            None
        };
        Ok(Self {
            has_shortcut,
            norm1,
            conv1,
            norm2,
            conv2,
            shortcut,
        })
    }
}

pub struct VaeMidAttnW {
    pub group_norm: VaeNormW,
    pub to_q: VaeConvW,
    pub to_k: VaeConvW,
    pub to_v: VaeConvW,
    pub to_out: VaeConvW,
}

impl VaeMidAttnW {
    fn load(st: &MappedSafeTensors, prefix: &str, ch: i32) -> Result<Self, String> {
        Ok(Self {
            group_norm: VaeNormW::load(st, &format!("{prefix}.group_norm"), ch)?,
            to_q: VaeConvW::load(st, &format!("{prefix}.to_q"), ch, ch, 1, 1, 1, false)?,
            to_k: VaeConvW::load(st, &format!("{prefix}.to_k"), ch, ch, 1, 1, 1, false)?,
            to_v: VaeConvW::load(st, &format!("{prefix}.to_v"), ch, ch, 1, 1, 1, false)?,
            to_out: VaeConvW::load(st, &format!("{prefix}.to_out.0"), ch, ch, 1, 1, 1, false)?,
        })
    }
}

pub struct VaeMidW {
    pub resnet0: VaeResnetW,
    pub attn: VaeMidAttnW,
    pub resnet1: VaeResnetW,
}

impl VaeMidW {
    fn load(st: &MappedSafeTensors, prefix: &str, ch: i32) -> Result<Self, String> {
        Ok(Self {
            resnet0: VaeResnetW::load(st, &format!("{prefix}.resnets.0"), ch, ch)?,
            attn: VaeMidAttnW::load(st, &format!("{prefix}.attentions.0"), ch)?,
            resnet1: VaeResnetW::load(st, &format!("{prefix}.resnets.1"), ch, ch)?,
        })
    }
}

pub struct VaeDownW {
    pub resnets: [VaeResnetW; 2],
    pub has_downsample: bool,
    pub temporal_down: bool,
    pub downsample: Option<VaeConvW>,
}

pub struct VaeEncoderW {
    pub conv_in: VaeConvW,
    pub down: Vec<VaeDownW>,
    pub mid: VaeMidW,
    pub norm_out: VaeNormW,
    pub conv_out: VaeConvW,
}

const ENC_CH: [i32; 4] = [128, 256, 512, 512];
const DEC_CH: [i32; 4] = [512, 512, 256, 128];

impl VaeEncoderW {
    pub fn load(st: &MappedSafeTensors) -> Result<Self, String> {
        let conv_in = VaeConvW::load(st, "encoder.conv_in", ENC_CH[0], 3, 3, 3, 3, true)?;
        let mut down = Vec::with_capacity(4);
        let mut c_in = ENC_CH[0];
        for i in 0..4usize {
            let c_out = ENC_CH[i];
            let bp = format!("encoder.down_blocks.{i}");
            let r0 = VaeResnetW::load(st, &format!("{bp}.resnets.0"), c_in, c_out)?;
            let r1 = VaeResnetW::load(st, &format!("{bp}.resnets.1"), c_out, c_out)?;
            let has_downsample = i < 3;
            let temporal_down = (1..3).contains(&i);
            let downsample = if has_downsample {
                let kt = if temporal_down { 3 } else { 1 };
                Some(VaeConvW::load(
                    st,
                    &format!("{bp}.downsamplers.0.conv"),
                    c_out,
                    c_out,
                    kt,
                    3,
                    3,
                    false,
                )?)
            } else {
                None
            };
            down.push(VaeDownW {
                resnets: [r0, r1],
                has_downsample,
                temporal_down,
                downsample,
            });
            c_in = c_out;
        }
        let mid = VaeMidW::load(st, "encoder.mid_block", ENC_CH[3])?;
        let norm_out = VaeNormW::load(st, "encoder.conv_norm_out", ENC_CH[3])?;
        let conv_out = VaeConvW::load(st, "encoder.conv_out", 32, ENC_CH[3], 3, 3, 3, false)?;
        Ok(Self {
            conv_in,
            down,
            mid,
            norm_out,
            conv_out,
        })
    }
}

pub struct VaeUpW {
    pub resnets: [VaeResnetW; 3],
    pub has_upsample: bool,
    pub temporal_up: bool,
    pub upscale_conv: Option<VaeConvW>,
    pub conv: Option<VaeConvW>,
}

pub struct VaeDecoderW {
    pub conv_in: VaeConvW,
    pub mid: VaeMidW,
    pub up: Vec<VaeUpW>,
    pub norm_out: VaeNormW,
    pub conv_out: VaeConvW,
}

impl VaeDecoderW {
    pub fn load(st: &MappedSafeTensors) -> Result<Self, String> {
        let conv_in = VaeConvW::load(st, "decoder.conv_in", DEC_CH[0], 16, 3, 3, 3, false)?;
        let mid = VaeMidW::load(st, "decoder.mid_block", DEC_CH[0])?;
        let mut up = Vec::with_capacity(4);
        let mut c_in = DEC_CH[0];
        for i in 0..4usize {
            let c_out = DEC_CH[i];
            let bp = format!("decoder.up_blocks.{i}");
            let r0 = VaeResnetW::load(st, &format!("{bp}.resnets.0"), c_in, c_out)?;
            let r1 = VaeResnetW::load(st, &format!("{bp}.resnets.1"), c_out, c_out)?;
            let r2 = VaeResnetW::load(st, &format!("{bp}.resnets.2"), c_out, c_out)?;
            let has_upsample = i < 3;
            let temporal_up = i < 2;
            let (upscale_conv, conv) = if has_upsample {
                let tr = if temporal_up { 2 } else { 1 };
                let upc = VaeConvW::load(
                    st,
                    &format!("{bp}.upsamplers.0.upscale_conv"),
                    c_out * 4 * tr,
                    c_out,
                    1,
                    1,
                    1,
                    false,
                )?;
                let c = VaeConvW::load(
                    st,
                    &format!("{bp}.upsamplers.0.conv"),
                    c_out,
                    c_out,
                    3,
                    3,
                    3,
                    false,
                )?;
                (Some(upc), Some(c))
            } else {
                (None, None)
            };
            up.push(VaeUpW {
                resnets: [r0, r1, r2],
                has_upsample,
                temporal_up,
                upscale_conv,
                conv,
            });
            c_in = c_out;
        }
        let norm_out = VaeNormW::load(st, "decoder.conv_norm_out", DEC_CH[3])?;
        let conv_out = VaeConvW::load(st, "decoder.conv_out", 3, DEC_CH[3], 3, 3, 3, false)?;
        Ok(Self {
            conv_in,
            mid,
            up,
            norm_out,
            conv_out,
        })
    }
}

// ---------------------------------------------------------------------------
// EMA VAE host dimension metadata (no device allocation)
// ---------------------------------------------------------------------------
// These mirror the loader tree and forward-channel tracking so the encoder /
// decoder shape flow can be validated on the host (offline tests and a
// pre-flight check in the engine) with the same helpers the runtime forward
// uses.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VaeConvDims {
    pub c_out: i32,
    pub c_in: i32,
    pub kt: i32,
    pub kh: i32,
    pub kw: i32,
}

impl VaeConvDims {
    pub fn is_1x1(&self) -> bool {
        self.kt == 1 && self.kh == 1 && self.kw == 1
    }

    fn make(
        c_out: i32,
        c_in: i32,
        kt: i32,
        kh: i32,
        kw: i32,
        prefix: &str,
    ) -> Result<Self, String> {
        if c_out <= 0 || c_in <= 0 || kt <= 0 || kh <= 0 || kw <= 0 {
            return Err(format!(
                "seedvr2 {prefix}.weight: invalid conv shape [{c_out}, {c_in}, {kt}, {kh}, {kw}]"
            ));
        }
        Ok(Self {
            c_out,
            c_in,
            kt,
            kh,
            kw,
        })
    }

    /// Read conv dimensions from a safetensors header without touching tensor
    /// data or device memory. Accepts the real 5D `[co, ci, kt, kh, kw]` layout
    /// and the 2D `[co, ci]` layout used by the mid-block attention linears.
    pub fn from_st(st: &MappedSafeTensors, prefix: &str) -> Result<Self, String> {
        let m = meta(st, &format!("{prefix}.weight"))?;
        let dims = |v: usize| -> Result<i32, String> {
            i32::try_from(v).map_err(|_| format!("seedvr2 {prefix}.weight: dimension exceeds i32"))
        };
        match m.shape.as_slice() {
            [co, ci, kt, kh, kw] => Self::make(
                dims(*co)?,
                dims(*ci)?,
                dims(*kt)?,
                dims(*kh)?,
                dims(*kw)?,
                prefix,
            ),
            [co, ci] => Self::make(dims(*co)?, dims(*ci)?, 1, 1, 1, prefix),
            other => Err(format!(
                "seedvr2 {prefix}.weight: unsupported conv shape {other:?}"
            )),
        }
    }
}

fn read_norm_channels(st: &MappedSafeTensors, prefix: &str) -> Result<i32, String> {
    let m = meta(st, &format!("{prefix}.weight"))?;
    match m.shape.as_slice() {
        [c] => {
            let c = i32::try_from(*c)
                .map_err(|_| format!("seedvr2 {prefix}.weight: channels exceed i32"))?;
            if c <= 0 {
                return Err(format!(
                    "seedvr2 {prefix}.weight: channels must be positive"
                ));
            }
            Ok(c)
        }
        other => Err(format!(
            "seedvr2 {prefix}.weight: expected 1D norm shape [c], got {other:?}"
        )),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaeResnetDims {
    pub norm1_c: i32,
    pub conv1: VaeConvDims,
    pub norm2_c: i32,
    pub conv2: VaeConvDims,
    pub shortcut: Option<VaeConvDims>,
}

impl VaeResnetDims {
    pub fn from_st(st: &MappedSafeTensors, prefix: &str) -> Result<Self, String> {
        let norm1_c = read_norm_channels(st, &format!("{prefix}.norm1"))?;
        let conv1 = VaeConvDims::from_st(st, &format!("{prefix}.conv1"))?;
        let norm2_c = read_norm_channels(st, &format!("{prefix}.norm2"))?;
        let conv2 = VaeConvDims::from_st(st, &format!("{prefix}.conv2"))?;
        let shortcut = if st.has(&format!("{prefix}.conv_shortcut.weight")) {
            Some(VaeConvDims::from_st(
                st,
                &format!("{prefix}.conv_shortcut"),
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1_c,
            conv1,
            norm2_c,
            conv2,
            shortcut,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaeMidAttnDims {
    pub norm_c: i32,
    pub to_q: VaeConvDims,
    pub to_k: VaeConvDims,
    pub to_v: VaeConvDims,
    pub to_out: VaeConvDims,
}

impl VaeMidAttnDims {
    pub fn from_st(st: &MappedSafeTensors, prefix: &str) -> Result<Self, String> {
        Ok(Self {
            norm_c: read_norm_channels(st, &format!("{prefix}.group_norm"))?,
            to_q: VaeConvDims::from_st(st, &format!("{prefix}.to_q"))?,
            to_k: VaeConvDims::from_st(st, &format!("{prefix}.to_k"))?,
            to_v: VaeConvDims::from_st(st, &format!("{prefix}.to_v"))?,
            to_out: VaeConvDims::from_st(st, &format!("{prefix}.to_out.0"))?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaeMidDims {
    pub resnet0: VaeResnetDims,
    pub attn: VaeMidAttnDims,
    pub resnet1: VaeResnetDims,
}

impl VaeMidDims {
    pub fn from_st(st: &MappedSafeTensors, prefix: &str) -> Result<Self, String> {
        Ok(Self {
            resnet0: VaeResnetDims::from_st(st, &format!("{prefix}.resnets.0"))?,
            attn: VaeMidAttnDims::from_st(st, &format!("{prefix}.attentions.0"))?,
            resnet1: VaeResnetDims::from_st(st, &format!("{prefix}.resnets.1"))?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaeDownDims {
    pub resnets: [VaeResnetDims; 2],
    pub has_downsample: bool,
    pub temporal_down: bool,
    pub downsample: Option<VaeConvDims>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaeEncoderDims {
    pub conv_in: VaeConvDims,
    pub down: Vec<VaeDownDims>,
    pub mid: VaeMidDims,
    pub norm_out_c: i32,
    pub conv_out: VaeConvDims,
}

impl VaeEncoderDims {
    pub fn from_st(st: &MappedSafeTensors) -> Result<Self, String> {
        let conv_in = VaeConvDims::from_st(st, "encoder.conv_in")?;
        let mut down = Vec::new();
        for i in 0..64usize {
            let bp = format!("encoder.down_blocks.{i}");
            if !st.has(&format!("{bp}.resnets.0.norm1.weight")) {
                break;
            }
            let r0 = VaeResnetDims::from_st(st, &format!("{bp}.resnets.0"))?;
            let r1 = VaeResnetDims::from_st(st, &format!("{bp}.resnets.1"))?;
            let dsp = format!("{bp}.downsamplers.0.conv");
            let has_downsample = st.has(&format!("{dsp}.weight"));
            let downsample = if has_downsample {
                Some(VaeConvDims::from_st(st, &dsp)?)
            } else {
                None
            };
            let temporal_down = downsample.as_ref().map(|d| d.kt == 3).unwrap_or(false);
            down.push(VaeDownDims {
                resnets: [r0, r1],
                has_downsample,
                temporal_down,
                downsample,
            });
        }
        if down.is_empty() {
            return Err("seedvr2 encoder.down_blocks: no blocks in header".into());
        }
        let mid = VaeMidDims::from_st(st, "encoder.mid_block")?;
        let norm_out_c = read_norm_channels(st, "encoder.conv_norm_out")?;
        let conv_out = VaeConvDims::from_st(st, "encoder.conv_out")?;
        Ok(Self {
            conv_in,
            down,
            mid,
            norm_out_c,
            conv_out,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaeUpDims {
    pub resnets: [VaeResnetDims; 3],
    pub has_upsample: bool,
    pub temporal_up: bool,
    pub upscale_conv: Option<VaeConvDims>,
    pub conv: Option<VaeConvDims>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaeDecoderDims {
    pub conv_in: VaeConvDims,
    pub mid: VaeMidDims,
    pub up: Vec<VaeUpDims>,
    pub norm_out_c: i32,
    pub conv_out: VaeConvDims,
}

impl VaeDecoderDims {
    pub fn from_st(st: &MappedSafeTensors) -> Result<Self, String> {
        let conv_in = VaeConvDims::from_st(st, "decoder.conv_in")?;
        let mid = VaeMidDims::from_st(st, "decoder.mid_block")?;
        let mut up = Vec::new();
        for i in 0..64usize {
            let bp = format!("decoder.up_blocks.{i}");
            if !st.has(&format!("{bp}.resnets.0.norm1.weight")) {
                break;
            }
            let r0 = VaeResnetDims::from_st(st, &format!("{bp}.resnets.0"))?;
            let r1 = VaeResnetDims::from_st(st, &format!("{bp}.resnets.1"))?;
            let r2 = VaeResnetDims::from_st(st, &format!("{bp}.resnets.2"))?;
            let upp = format!("{bp}.upsamplers.0.upscale_conv");
            let has_upsample = st.has(&format!("{upp}.weight"));
            let (upscale_conv, conv, temporal_up) = if has_upsample {
                let upc = VaeConvDims::from_st(st, &upp)?;
                let c = VaeConvDims::from_st(st, &format!("{bp}.upsamplers.0.conv"))?;
                let temporal_up = upc.c_in > 0 && upc.c_out == upc.c_in.saturating_mul(8);
                (Some(upc), Some(c), temporal_up)
            } else {
                (None, None, false)
            };
            up.push(VaeUpDims {
                resnets: [r0, r1, r2],
                has_upsample,
                temporal_up,
                upscale_conv,
                conv,
            });
        }
        if up.is_empty() {
            return Err("seedvr2 decoder.up_blocks: no blocks in header".into());
        }
        let norm_out_c = read_norm_channels(st, "decoder.conv_norm_out")?;
        let conv_out = VaeConvDims::from_st(st, "decoder.conv_out")?;
        Ok(Self {
            conv_in,
            mid,
            up,
            norm_out_c,
            conv_out,
        })
    }
}

impl VaeConvW {
    pub fn dims(&self) -> VaeConvDims {
        VaeConvDims {
            c_out: self.c_out,
            c_in: self.c_in,
            kt: self.kt,
            kh: self.kh,
            kw: self.kw,
        }
    }
}

impl VaeResnetW {
    pub fn dims(&self) -> VaeResnetDims {
        VaeResnetDims {
            norm1_c: self.norm1.channels,
            conv1: self.conv1.dims(),
            norm2_c: self.norm2.channels,
            conv2: self.conv2.dims(),
            shortcut: self.shortcut.as_ref().map(|s| s.dims()),
        }
    }
}

impl VaeMidAttnW {
    pub fn dims(&self) -> VaeMidAttnDims {
        VaeMidAttnDims {
            norm_c: self.group_norm.channels,
            to_q: self.to_q.dims(),
            to_k: self.to_k.dims(),
            to_v: self.to_v.dims(),
            to_out: self.to_out.dims(),
        }
    }
}

impl VaeMidW {
    pub fn dims(&self) -> VaeMidDims {
        VaeMidDims {
            resnet0: self.resnet0.dims(),
            attn: self.attn.dims(),
            resnet1: self.resnet1.dims(),
        }
    }
}

impl VaeDownW {
    pub fn dims(&self) -> VaeDownDims {
        VaeDownDims {
            resnets: [self.resnets[0].dims(), self.resnets[1].dims()],
            has_downsample: self.has_downsample,
            temporal_down: self.temporal_down,
            downsample: self.downsample.as_ref().map(|d| d.dims()),
        }
    }
}

impl VaeEncoderW {
    pub fn dims(&self) -> VaeEncoderDims {
        VaeEncoderDims {
            conv_in: self.conv_in.dims(),
            down: self.down.iter().map(|b| b.dims()).collect(),
            mid: self.mid.dims(),
            norm_out_c: self.norm_out.channels,
            conv_out: self.conv_out.dims(),
        }
    }
}

impl VaeUpW {
    pub fn dims(&self) -> VaeUpDims {
        VaeUpDims {
            resnets: [
                self.resnets[0].dims(),
                self.resnets[1].dims(),
                self.resnets[2].dims(),
            ],
            has_upsample: self.has_upsample,
            temporal_up: self.temporal_up,
            upscale_conv: self.upscale_conv.as_ref().map(|c| c.dims()),
            conv: self.conv.as_ref().map(|c| c.dims()),
        }
    }
}

impl VaeDecoderW {
    pub fn dims(&self) -> VaeDecoderDims {
        VaeDecoderDims {
            conv_in: self.conv_in.dims(),
            mid: self.mid.dims(),
            up: self.up.iter().map(|b| b.dims()).collect(),
            norm_out_c: self.norm_out.channels,
            conv_out: self.conv_out.dims(),
        }
    }
}

/// Convenience: `K_VAE_SCALE` re-export used by the engine for latent scaling.
pub fn vae_scale() -> f32 {
    K_VAE_SCALE
}

/// Groups constant re-export used by the engine.
pub fn vae_groups() -> i32 {
    K_VAE_GROUPS
}
