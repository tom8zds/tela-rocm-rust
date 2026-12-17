// Native H3 adapter for Comfy Kitchen v0.2.41. The DiT has BF16 D128
// inputs. The video VAE uses FP32 post-RoPE Q/K and FP16 V at D64.
// Both paths finish reading V before writing any output.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#ifdef TELA_GFX1100
#include "comfy_kitchen/launchers.h"
#include "comfy_kitchen/sage_attention/dense_mask.h"
extern "C" {
void launch_sage_quant_qk_int8(const void*, void*, void*, const void*, void*, void*, void*, int,
                               int, int, int, int, int, int, int, int64_t, int64_t, int64_t,
                               int64_t, int64_t, int64_t, int, int, hipStream_t,
                               const SageDenseMask16*);
void launch_sage_quant_v_int8(const void*, void*, void*, int, int, int, int, int, int64_t, int64_t,
                              int64_t, int, hipStream_t, bool);
void tela_ck_dense(const int8_t*, const int8_t*, const int8_t*, void*, const float*, const float*,
                   const float*, int, int, int, int, int, float, hipStream_t, bool);
}
namespace {
struct DensePlan {
    int qp, kp;
    size_t q, k, vt, qs, ks, vs, anchors, total = 0;
    size_t take(size_t n) {
        const auto offset = total;
        total += (n + 15) & ~size_t(15);
        return offset;
    }
    DensePlan(int rows, int heads, int dim, int reuse_q = 0) {
        qp = (rows + 127) / 128 * 128;
        kp = (rows + 63) / 64 * 64;
        const size_t h = heads;
        q = take(h * rows * dim);
        k = take(reuse_q == 2 ? 0 : h * rows * dim);
        vt = take(reuse_q ? 0 : h * kp * dim);
        qs = take(h * qp * sizeof(float));
        ks = take(h * (kp / 16) * sizeof(float));
        vs = take(h * dim * sizeof(float));
        anchors = take(h * sizeof(int));
    }
};
}
#endif

// No C++ exception can cross the Rust boundary. The layout is also queried
// during admission, before a single video block is loaded into VRAM.
extern "C" size_t tela_ck_workspace(int mode, int rows, int heads, size_t* counts, size_t* packed_v, int reuse_q) noexcept {
#ifdef TELA_GFX1100
    if (rows < 1 || rows > 65535 || heads < 1 || heads > 56) return 0;
    // 0: keep Q, 1: pack V in Q, 2: also pack K in its second half.
    // 3 reuses SOL preprocessing scratch on top of 2, not a third half of Q.
    const bool live_only = reuse_q == 3;
    if (live_only && mode != 2 && mode != 3) return 0;
    if (reuse_q < 0 || reuse_q > 3 || (reuse_q && (mode == 4 || packed_v)) ||
        (reuse_q == 2 && mode >= 6)) return 0;
    if (mode == 1 || mode == 5) {
        const DensePlan p(rows, heads, 128, reuse_q);
        if (packed_v) *packed_v = p.vt;
        return p.total;
    }
    if (mode == 4) return (heads == 32 && rows <= 7 * 16 * 16 + 5)
        ? DensePlan(rows, heads, 64).total : 0;
    // Diagnostic modes 6/7 vary loads and 8/9 vary dispatch order only.
    if (mode != 2 && mode != 3 && (mode < 6 || mode > 9)) return 0;
    try {
        int64_t fields[48];
        const int n = sol_attn_plan(1, rows, heads, 0, fields, 48, reuse_q != 0, reuse_q >= 2, live_only);
        if (n < 1 || n > 48) return 0;
        size_t total = 0;
        for (int i = 0; i < n; ++i) {
            if (packed_v && !std::strcmp(sol_attn_plan_names[i], "vTi")) *packed_v = fields[i];
            if (counts && !std::strcmp(sol_attn_plan_names[i], "cnt")) *counts = fields[i];
            if (!std::strcmp(sol_attn_plan_names[i], "total")) total = fields[i];
        }
        return total;
    } catch (...) { return 0; }
#else
    return 0;
#endif
}

extern "C" int tela_ck_video(const void* q, const void* k, const void* v, void* out,
                             void* workspace, size_t bytes, int mode, int rows,
                             int heads, float scale, float tau, int sinks, int suffix,
                             void* external_v, size_t q_bytes, const int32_t* query_order,
                             int pilot_heads, void* head_stats, size_t stats_bytes, int zero_heads, int samples, int reuse_k) noexcept {
#ifdef TELA_GFX1100
    if (reuse_k && ((reuse_k != 1 && reuse_k != 2) || !external_v || query_order || pilot_heads))
        return int(hipErrorInvalidValue);
    const int reuse_q = external_v ? 1 + reuse_k : 0;
    const bool live_only = reuse_q == 3;
    const auto need = tela_ck_workspace(mode, rows, heads, nullptr, nullptr, reuse_q);
    if (!need || bytes < need || !q || !k || !v || !out || !workspace ||
        sinks < 0 || sinks > (rows + 63) / 64 || suffix < 0 || suffix > (rows + 63) / 64) return int(hipErrorInvalidValue);
    const size_t half = size_t((rows + 63) / 64 * 64) * heads * 128;
    if (external_v && (external_v != q || q_bytes < half * (reuse_k ? 2 : 1) ||
                       external_v == k || external_v == v || external_v == out || external_v == workspace))
        return int(hipErrorInvalidValue);
    auto* external_k = reuse_k ? static_cast<int8_t*>(external_v) + half : nullptr;
    if (query_order && mode != 3) return int(hipErrorInvalidValue);
    // -1 preserves the original all-key promotion diagnostic. Otherwise
    // zero_heads is the number at tau=0, the remaining pilots use tau=0.5.
    if (zero_heads < -1 || zero_heads > pilot_heads ||
        (zero_heads >= 0 && (!pilot_heads || tau != 1.f))) return int(hipErrorInvalidValue);
    if (pilot_heads ? (samples != 2 && samples != 4 && samples != 8) : samples != 0)
        return int(hipErrorInvalidValue);
    if (pilot_heads < 0 || pilot_heads > heads || (pilot_heads &&
        (mode != 3 || query_order || !head_stats || stats_bytes < size_t(heads) * 8 ||
         rows < 1024 || (suffix < rows/64 ? suffix : rows/64) - sinks < 8)))
        return int(hipErrorInvalidValue);
    const bool decoder = mode == 4;
    const int dim = decoder ? 64 : 128;
    const int64_t step = int64_t(heads) * dim, batch = int64_t(rows) * step;
    try {
        const bool dense_tiled = mode == 5;
        if (mode == 1 || dense_tiled || decoder) {
            const DensePlan p(rows, heads, dim, reuse_q);
            auto* data = static_cast<int8_t*>(workspace);
            auto* qs = reinterpret_cast<float*>(data + p.qs);
            auto* ks = reinterpret_cast<float*>(data + p.ks);
            auto* vs = reinterpret_cast<float*>(data + p.vs);
            // Input is BTHD, the two quantized operands are BHTD. The dense
            // kernel writes BTHD directly, avoiding a second output transpose.
            // The unmasked quantizer launches Q, then K on the same stream.
            // K may therefore use the tail of Q, but never the live BF16 K.
            auto* ki = external_k ? external_k : data + p.k;
            launch_sage_quant_qk_int8(q, data + p.q, qs, k, ki, ks, data + p.anchors,
                1, heads, rows, p.qp, heads, rows, p.kp / 16, dim,
                batch, dim, step, batch, dim, step, decoder ? 0 : 2, rows <= 256 ? 4 : dim, nullptr, nullptr);
            // Q/K quantization above has consumed BF16 Q on this stream.
            auto* vt = external_v ? static_cast<int8_t*>(external_v) : data + p.vt;
            launch_sage_quant_v_int8(v, vt, vs, 1, heads, rows, dim, p.kp,
                                    batch, dim, step, decoder ? 1 : 2, nullptr, dense_tiled);
            tela_ck_dense(data + p.q, ki, vt, out,
                          qs, ks, vs, rows, heads, p.qp, p.kp, dim, scale, nullptr, dense_tiled);
        } else {
            // Keep all text, audio and visual conditioning in exact blocks.
            // The optional pooled tail always contributes. No token augmentation.
            const int stage = mode >= 6 ? mode - 5 : 0;
            launch_sol_attn(q, k, v, out, workspace, 1, rows, heads, 128, 0, tau, scale,
                            nullptr, nullptr, nullptr, 1, 0, sinks, 0, sinks,
                            batch, step, 128, batch, step, 128, batch, step, 128, 0, nullptr, suffix, mode == 3 || stage != 0, external_v, query_order,
                            pilot_heads, head_stats, zero_heads, samples, stage, external_k, live_only);
        }
        return int(hipGetLastError());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Comfy Kitchen HIP: %s\n", e.what());
        return int(hipErrorUnknown);
    } catch (...) { return int(hipErrorUnknown); }
#else
    return int(hipErrorNotSupported);
#endif
}
