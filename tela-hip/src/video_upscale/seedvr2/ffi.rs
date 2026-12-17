//! Raw `extern "C"` bindings for SeedVR2 HIP kernels (`csrc/seedvr2.hip`) and the
//! reusable RelayVSR GEMM/norm/noise wrappers (`csrc/relayvsr.hip`).

use std::ffi::c_void;
use std::os::raw::c_int;

pub use crate::video_upscale::ffi::*;

extern "C" {
    // seedvr2.hip kernels
    pub fn seedvr2_stage_ada(
        emb: *const c_void,
        p0: *const c_void,
        p1: *const c_void,
        p2: *const c_void,
        p3: *const c_void,
        p4: *const c_void,
        p5: *const c_void,
        mod_out: *mut f32,
        dim: c_int,
    ) -> c_int;
    pub fn seedvr2_stage_vid_out_ada(
        emb: *const c_void,
        out_shift: *const c_void,
        out_scale: *const c_void,
        shift: *mut f32,
        scale: *mut f32,
        dim: c_int,
    ) -> c_int;
    pub fn seedvr2_ada_norm(
        x: *const c_void,
        w: *const c_void,
        shift: *const f32,
        scale: *const f32,
        out: *mut c_void,
        rows: c_int,
        cols: c_int,
        eps: f32,
    ) -> c_int;
    pub fn seedvr2_patchify(
        x: *const f32,
        cond: *const f32,
        out: *mut c_void,
        t: c_int,
        h: c_int,
        w: c_int,
    ) -> c_int;
    pub fn seedvr2_unpatchify(
        tok: *const c_void,
        out: *mut f32,
        t: c_int,
        h: c_int,
        w: c_int,
    ) -> c_int;
    pub fn seedvr2_pack_qkv(
        vid_qkv: *const c_void,
        txt_qkv: *const c_void,
        nq_v: *const c_void,
        nk_v: *const c_void,
        nq_t: *const c_void,
        nk_t: *const c_void,
        freqs: *const f32,
        meta: *const c_void,
        out: *mut c_void,
        total_rows: c_int,
        heads: c_int,
        freqs_per_axis: c_int,
        txt_len: c_int,
        rope_kind: c_int,
        eps: f32,
    ) -> c_int;
    pub fn seedvr2_attn_packed(
        qkv: *const c_void,
        out: *mut c_void,
        row_seg: *const c_int,
        cu_seqlens: *const c_int,
        rows: c_int,
        heads: c_int,
    ) -> c_int;
    pub fn seedvr2_unpack_vid(
        win: *const c_void,
        vid_out: *mut c_void,
        scatter: *const c_int,
        vid_rows: c_int,
        dim: c_int,
    ) -> c_int;
    pub fn seedvr2_unpack_txt(
        win: *const c_void,
        txt_out: *mut c_void,
        offsets: *const c_int,
        txt_len: c_int,
        num_windows: c_int,
        dim: c_int,
    ) -> c_int;
    pub fn seedvr2_scale_f32(x: *mut f32, count: i64, s: f32) -> c_int;
    pub fn seedvr2_scale_add_f32(x: *mut f32, v: *const f32, count: i64, dt: f32) -> c_int;
    pub fn seedvr2_fill_normal_f32(out: *mut f32, count: i64, seed: u64) -> c_int;
    pub fn seedvr2_rgb_u8_to_bf16_pad(
        rgb: *const c_void,
        out: *mut c_void,
        t_in: c_int,
        h_in: c_int,
        w_in: c_int,
        t_pad: c_int,
        h_pad: c_int,
        w_pad: c_int,
    ) -> c_int;
    pub fn seedvr2_im2col_3d(
        x: *const c_void,
        cache: *const c_void,
        col: *mut c_void,
        row_start: c_int,
        row_count: c_int,
        frames_in: c_int,
        c_len: c_int,
        h_in: c_int,
        w_in: c_int,
        channels: c_int,
        kt: c_int,
        stride_t: c_int,
        pad_t: c_int,
        replicate: c_int,
        stride: c_int,
        pad: c_int,
        h_out: c_int,
        w_out: c_int,
    ) -> c_int;
    pub fn seedvr2_collapse_t1(
        w: *const c_void,
        out: *mut c_void,
        c_out: c_int,
        c_in: c_int,
    ) -> c_int;
    pub fn seedvr2_cache_update(
        dst: *mut c_void,
        old_cache: *const c_void,
        x: *const c_void,
        frames_in: c_int,
        cache_sz: c_int,
        frame_elems: i64,
        has_prev: c_int,
    ) -> c_int;
    pub fn seedvr2_group_norm(
        x: *const c_void,
        w: *const f32,
        b: *const f32,
        out: *mut c_void,
        frames: c_int,
        hw: c_int,
        channels: c_int,
        groups: c_int,
        eps: f32,
        silu: c_int,
    ) -> c_int;
    pub fn seedvr2_mid_attn(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        frames: c_int,
        hw: c_int,
        ch: c_int,
    ) -> c_int;
    pub fn seedvr2_pixel_shuffle_3d(
        src: *const c_void,
        dst: *mut c_void,
        frames_out: c_int,
        h: c_int,
        w: c_int,
        channels: c_int,
        tr: c_int,
        drop_head: c_int,
    ) -> c_int;
    pub fn seedvr2_split_latent(
        enc: *const c_void,
        lat: *mut f32,
        t_lat: c_int,
        h_lat: c_int,
        w_lat: c_int,
        scale: f32,
    ) -> c_int;
    pub fn seedvr2_unscale_latent(
        lat: *const f32,
        dst: *mut c_void,
        t_lat: c_int,
        h_lat: c_int,
        w_lat: c_int,
        inv_scale: f32,
    ) -> c_int;
}
