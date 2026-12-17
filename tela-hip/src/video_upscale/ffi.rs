//! Raw `extern "C"` bindings for the RelayVSR HIP kernels (`csrc/relayvsr.hip`).
//!
//! All pointer parameters are declared as `c_void` and all scalars as fixed-width
//! Rust integers so the ABI matches the C wrappers without bindgen. The wrappers
//! launch on the default HIP stream and return `hipGetLastError()`.

use std::ffi::c_void;
use std::os::raw::c_int;

extern "C" {
    pub fn relay_fill_normal_f32(out: *mut c_void, count: i64, seed: u64) -> c_int;
    pub fn relay_u8_to_lq(
        rgb: *const c_void,
        out: *mut c_void,
        frames: c_int,
        h_in: c_int,
        w_in: c_int,
        h_lat: c_int,
        w_lat: c_int,
        scale: c_int,
    ) -> c_int;
    pub fn relay_u8_to_lr_padded(
        rgb: *const c_void,
        out: *mut c_void,
        frames: c_int,
        h_in: c_int,
        w_in: c_int,
        h_lq: c_int,
        w_lq: c_int,
    ) -> c_int;
    pub fn relay_rms_norm_silu(
        x: *const c_void,
        w: *const c_void,
        out: *mut c_void,
        rows: c_int,
        cols: c_int,
        eps: f32,
    ) -> c_int;
    pub fn relay_ada_norm_center(
        x: *const c_void,
        shift: *const c_void,
        scale: *const c_void,
        out: *mut c_void,
        rows: c_int,
        cols: c_int,
        eps: f32,
    ) -> c_int;
    pub fn relay_layer_norm(
        x: *const c_void,
        w: *const c_void,
        b: *const c_void,
        out: *mut c_void,
        rows: c_int,
        cols: c_int,
        eps: f32,
    ) -> c_int;
    pub fn relay_rms_norm_bf16(
        x: *const c_void,
        w: *const c_void,
        out: *mut c_void,
        rows: c_int,
        cols: c_int,
        eps: f32,
    ) -> c_int;
    pub fn relay_rms_norm_add_embed(
        x: *const c_void,
        w: *const c_void,
        embed: *const c_void,
        out: *mut c_void,
        rows: c_int,
        cols: c_int,
        eps: f32,
    ) -> c_int;
    pub fn relay_full_rmsnorm_rope_hd128(
        x: *mut c_void,
        w: *const c_void,
        rope: *const c_void,
        rows: c_int,
        dim: c_int,
        eps: f32,
    ) -> c_int;
    pub fn relay_q_rope_hd64(
        q_in: *const c_void,
        rope: *const c_void,
        q_out: *mut c_void,
        rows: c_int,
        q_heads: c_int,
        qkv_stride: c_int,
    ) -> c_int;
    pub fn relay_kv_norm_rope_hd64(
        k_in: *const c_void,
        v_in: *const c_void,
        key_norm: *const c_void,
        val_norm: *const c_void,
        rope: *const c_void,
        k_raw_out: *mut c_void,
        k_rot_out: *mut c_void,
        v_out: *mut c_void,
        rows: c_int,
        kv_heads: c_int,
        qkv_stride: c_int,
        eps: f32,
    ) -> c_int;
    pub fn relay_apply_rope_hd64(
        src: *const c_void,
        rope: *const c_void,
        dst: *mut c_void,
        rows: c_int,
        heads: c_int,
    ) -> c_int;
    pub fn relay_stage_block_mod(
        e0: *const c_void,
        blk_mod: *const c_void,
        out: *mut c_void,
        count: c_int,
    ) -> c_int;
    pub fn relay_stage_head_mod(
        e: *const c_void,
        head_mod: *const c_void,
        shift: *mut c_void,
        scale: *mut c_void,
        dim: c_int,
    ) -> c_int;
    pub fn relay_convrot_quant_bf16(
        x: *const c_void,
        rows: c_int,
        cols: c_int,
        apply_gelu: c_int,
        q: *mut c_void,
        sx: *mut c_void,
    ) -> c_int;
    pub fn relay_gemm_bf16(
        x: *const c_void,
        w: *const c_void,
        bias_bf16: *const c_void,
        bias_f32: *const c_void,
        out: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        mode: c_int,
        gate: *const c_void,
        residual: *const c_void,
    ) -> c_int;
    pub fn relay_gemm_int8(
        q: *const c_void,
        w: *const c_void,
        sx: *const c_void,
        sw: *const c_void,
        bias_bf16: *const c_void,
        out: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        mode: c_int,
        gate: *const c_void,
        residual: *const c_void,
    ) -> c_int;
    pub fn relay_im2col_2d_bf16(
        x: *const c_void,
        col: *mut c_void,
        frames: c_int,
        h_in: c_int,
        w_in: c_int,
        c_in: c_int,
        stride: c_int,
        pad: c_int,
        h_out: c_int,
        w_out: c_int,
        row_start: c_int,
        row_count: c_int,
    ) -> c_int;
    pub fn relay_conv2d_3ch_s2_silu(
        x: *const c_void,
        w_ohwi: *const c_void,
        bias: *const c_void,
        out: *mut c_void,
        h_in: c_int,
        w_in: c_int,
    ) -> c_int;
    pub fn relay_silu_inplace(x: *mut c_void, count: i64) -> c_int;
    pub fn relay_gelu_inplace(x: *mut c_void, count: i64) -> c_int;
    pub fn relay_swiglu(
        gate_up: *const c_void,
        out: *mut c_void,
        rows: c_int,
        cols: c_int,
    ) -> c_int;
    pub fn relay_patch_gather_2x2_f32(
        x_cthw: *const c_void,
        out: *mut c_void,
        total_frames: c_int,
        start_frame: c_int,
        frames: c_int,
        h_lat: c_int,
        w_lat: c_int,
        channels: c_int,
    ) -> c_int;
    pub fn relay_patch_embed_add(
        patch_in: *const c_void,
        w_f32: *const c_void,
        bias_f32: *const c_void,
        hidden: *mut c_void,
        rows: c_int,
        dim: c_int,
    ) -> c_int;
    pub fn relay_unpatchify_flow(
        head_out: *const c_void,
        x1_cthw: *const c_void,
        z0: *mut c_void,
        total_frames: c_int,
        start_frame: c_int,
        frames: c_int,
        h_lat: c_int,
        w_lat: c_int,
        channels: c_int,
    ) -> c_int;
    pub fn relay_kv_cache_quantize(
        src_k: *const c_void,
        src_v: *const c_void,
        cache_k: *mut c_void,
        scale_k: *mut c_void,
        cache_v: *mut c_void,
        scale_v: *mut c_void,
        src_frames: c_int,
        store_new: c_int,
        dst_offset: c_int,
        hw: c_int,
        heads: c_int,
    ) -> c_int;
    pub fn relay_kv_cache_dequantize(
        cache_k: *const c_void,
        scale_k: *const c_void,
        cache_v: *const c_void,
        scale_v: *const c_void,
        dst_k: *mut c_void,
        dst_v: *mut c_void,
        past_frames: c_int,
        hw: c_int,
        heads: c_int,
    ) -> c_int;
    pub fn relay_copy_bytes(dst: *mut c_void, src: *const c_void, bytes: i64) -> c_int;
    pub fn relay_attn_window_hd64(
        q: *const c_void,
        out: *mut c_void,
        rows: c_int,
        h: c_int,
        w: c_int,
        q_heads: c_int,
        kv_heads: c_int,
        k0: *const c_void,
        v0: *const c_void,
        wh0: c_int,
        ww0: c_int,
        k1: *const c_void,
        v1: *const c_void,
        wh1: c_int,
        ww1: c_int,
        k2: *const c_void,
        v2: *const c_void,
        wh2: c_int,
        ww2: c_int,
        k3: *const c_void,
        v3: *const c_void,
        wh3: c_int,
        ww3: c_int,
        num_planes: c_int,
        clamp: c_int,
    ) -> c_int;
    pub fn relay_attn_window_hd128_dit(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        k_past: *const c_void,
        v_past: *const c_void,
        out: *mut c_void,
        fc: c_int,
        past: c_int,
        h: c_int,
        w: c_int,
        heads: c_int,
        win_h: c_int,
        win_w: c_int,
        temporal_window: c_int,
    ) -> c_int;
    pub fn relay_attn_dense_hd128(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        rows: c_int,
        kv_rows: c_int,
        heads: c_int,
    ) -> c_int;
    pub fn relay_fused_residual_bicubic_u8(
        res: *const c_void,
        lr_padded: *const c_void,
        out: *mut c_void,
        h_lat: c_int,
        w_lat: c_int,
        out_h: c_int,
        out_w: c_int,
        detail: f32,
        scale: c_int,
    ) -> c_int;
}
