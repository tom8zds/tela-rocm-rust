// H3 text-to-image adapter for CK RDNA2. All input/output rows are contiguous
// [T,56,128] BF16. The shared projection buffer is dead until out_proj.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cmath>
#include <cstring>
#include "comfy_kitchen/sage_attention/sage_attn_gfx103x.h"

namespace {
using BF = __hip_bfloat16;
using namespace sageattn_gfx103x;
constexpr int H = 56, D = 128, C = H * D;

// One wave reads 32 adjacent channels. Each channel's reduction order is
// fixed and includes every live key, including the final partial group.
__global__ void prepare(const BF* q, const BF* k, const BF* v, __half* fv,
                        BF* mean, unsigned* invalid, int rows) {
    __shared__ float partial[8][32];
    const int x = threadIdx.x, y = threadIdx.y, c = blockIdx.x * 32 + x;
    float sum = 0;
    unsigned bad = 0;
    for (int t = y; t < rows; t += 8) {
        const int i = t * C + c;
        const float qi = __bfloat162float(q[i]), ki = __bfloat162float(k[i]);
        const float vi = __bfloat162float(v[i]);
        // Fail closed for NaN, infinity, V overflow, and finite Q/K too large
        // to guarantee a finite centered dot and score difference in FP32.
        if (!(fabsf(qi) <= 0x1p55f && fabsf(ki) <= 0x1p55f && fabsf(vi) <= 65504.f)) bad = 1;
        sum += ki;
        fv[i] = __float2half_rn(vi);
    }
    if (bad) atomicExch(invalid, 1u);
    partial[y][x] = sum;
    __syncthreads();
    if (!y) {
        for (int j = 1; j < 8; ++j) sum += partial[j][x];
        mean[c] = __float2bfloat16(sum / rows);
    }
}

#define HIP_CHECK(call) do { const hipError_t err = (call); if (err != hipSuccess) return err; } while (0)

int run(const BF* q, const BF* k, const BF* v, BF* out, int rows, int8_t* scratch,
        size_t bytes) {
    if (rows < 1 || rows > 65535) return hipErrorInvalidValue;
    const int64_t n = rows * C, hd = rows * D;
    const int64_t qg = (rows + kQuantGroupQ - 1) / kQuantGroupQ;
    const int64_t kg = (rows + kQuantGroupK - 1) / kQuantGroupK;
    const size_t need = 4 * n + 2 * C + 4 * (H * (qg + kg) + 1);
    if (bytes < need) return hipErrorInvalidValue;
    int device;
    HIP_CHECK(hipGetDevice(&device));
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, device));
    if (std::strncmp(prop.gcnArchName, "gfx1030", 7) ||
        (prop.gcnArchName[7] && prop.gcnArchName[7] != ':')) return hipErrorInvalidDevice;
    const void* buffers[] = {q, k, v, out, scratch};
    for (const void* p : buffers) {
        if (!p || reinterpret_cast<uintptr_t>(p) % 16) return hipErrorInvalidValue;
        hipPointerAttribute_t attr{};
        HIP_CHECK(hipPointerGetAttributes(&attr, p));
        if (attr.device != device || attr.devicePointer != p) return hipErrorInvalidDevicePointer;
    }
    auto* qi = scratch;
    auto* ki = qi + n;
    auto* fv = reinterpret_cast<__half*>(ki + n);
    auto* mean = reinterpret_cast<BF*>(fv + n);
    auto* qs = reinterpret_cast<float*>(mean + C);
    auto* ks = qs + H * qg;
    auto* invalid = reinterpret_cast<unsigned*>(ks + H * kg);

    // Match the default stream used by split/RoPE and the next projection.
    hipStream_t stream = nullptr;
    HIP_CHECK(hipMemsetAsync(invalid, 0, sizeof(unsigned), stream));
    prepare<<<C / 32, dim3(32, 8), 0, stream>>>(q, k, v, fv, mean, invalid, rows);
    HIP_CHECK(hipGetLastError());
    unsigned bad = 0;
    HIP_CHECK(hipMemcpy(&bad, invalid, sizeof(bad), hipMemcpyDeviceToHost));
    if (bad) return -1;
    // CK packs Q and K in [H,T,D]. Scales are contiguous [H,groups].
    const QuantArgs quant{q, k, mean, qi, ki, qs, ks, 1, H, H, rows, rows, D,
                          n, C, D, n, C, D, qg, kg, 1.0 / std::sqrt(double(D))};
    gfx103x_launch_quant_qk(quant, stream);
    HIP_CHECK(hipGetLastError());
    const AttnArgs attn{qi, ki, fv, out, qs, ks, 1, H, H, rows, rows, D,
                        n, D, hd, n, D, hd, n, C, D, n, C, D, H * qg, qg, H * kg, kg};
    gfx103x_launch_attn(attn, stream);
    return hipGetLastError();
}
}  // namespace

extern "C" int hip_image_ck_rdna2(const BF* q, const BF* k, const BF* v, BF* out,
                                   int rows, int8_t* scratch, size_t bytes) noexcept {
    try {
        return run(q, k, v, out, rows, scratch, bytes);
    } catch (...) {
        return -2;
    }
}
