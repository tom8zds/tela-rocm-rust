// H3 region-inpaint sampling protection kernels. These mirror the reference
// mask_input, head velocity mask and mask_output+Euler equations without
// changing the ordinary generation kernels.
#include <hip/hip_runtime.h>
#pragma clang fp contract(off)

namespace {
__host__ inline bool finite_host(float v) { return v == v && v - v == 0.f; }
__device__ __forceinline__ float blend(float a, float p, float b, float q) {
    return __fadd_rn(__fmul_rn(a, p), __fmul_rn(b, q));
}

__global__ void inpaint_input(const float* __restrict__ x, const float* __restrict__ noise,
                              const float* __restrict__ clean, const float* __restrict__ mask,
                              float* __restrict__ out, int count, float aug) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float m = mask[i];
    const float injected = blend(aug, clean[i], 1.f - aug, noise[i]);
    out[i] = blend(m, x[i], 1.f - m, injected);
}

__global__ void inpaint_velocity(const float* __restrict__ x_in, const float* __restrict__ mask,
                                 float* __restrict__ denoised, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float m = mask[i];
    const float d = denoised[i];
    denoised[i] = blend(m, d, 1.f - m, x_in[i]);
}

__global__ void inpaint_euler(float* __restrict__ x, const float* __restrict__ pos,
                              const float* __restrict__ neg, const float* __restrict__ clean,
                              const float* __restrict__ mask, int count, float a, float b,
                              float cfg, float gain, unsigned* invalid) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float combined = neg ? __fadd_rn(neg[i], __fmul_rn(cfg, __fsub_rn(pos[i], neg[i])))
                               : pos[i];
    const float m = mask[i];
    const float denoised = blend(m, combined, 1.f - m, clean[i]);
    const float result = __fmul_rn(blend(a, x[i], b, denoised), gain);
    x[i] = result;
    if (invalid &&
        (!isfinite(pos[i]) || (neg && !isfinite(neg[i])) || !isfinite(clean[i]) ||
         !isfinite(mask[i]) || !isfinite(result))) {
        atomicOr(invalid, 1u);
    }
}
}

extern "C" int tela_video_inpaint_input(const float* x, const float* noise, const float* clean,
                                        const float* mask, float* out, int count, float aug) {
    if (!x || !noise || !clean || !mask || !out || count < 1 || count > 65535 * 96 ||
        x == out || noise == out || clean == out || mask == out || !finite_host(aug) ||
        !(aug >= 0.f && aug <= 1.f)) {
        return int(hipErrorInvalidValue);
    }
    inpaint_input<<<(count + 255) / 256, 256>>>(x, noise, clean, mask, out, count, aug);
    return int(hipGetLastError());
}

extern "C" int tela_video_inpaint_velocity(const float* x_in, const float* mask, float* denoised,
                                           int count) {
    if (!x_in || !mask || !denoised || count < 1 || count > 65535 * 96 || x_in == denoised ||
        mask == denoised) {
        return int(hipErrorInvalidValue);
    }
    inpaint_velocity<<<(count + 255) / 256, 256>>>(x_in, mask, denoised, count);
    return int(hipGetLastError());
}

extern "C" int tela_video_inpaint_euler(float* x, const float* pos, const float* neg,
                                        const float* clean, const float* mask, int count, float a,
                                        float b, float cfg, float gain, unsigned* invalid) {
    if (!x || !pos || !clean || !mask || !invalid || count < 1 || count > 65535 * 96 ||
        x == pos || x == neg || x == clean || x == mask || !finite_host(a) || !finite_host(b) ||
        !finite_host(cfg) || !finite_host(gain)) {
        return int(hipErrorInvalidValue);
    }
    inpaint_euler<<<(count + 255) / 256, 256>>>(x, pos, neg, clean, mask, count, a, b, cfg, gain,
                                                invalid);
    return int(hipGetLastError());
}
