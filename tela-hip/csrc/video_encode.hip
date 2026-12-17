// Causal H3 analysis transform. All feature maps are [time, height, width, channels].
// The temporal convolution does not read outside its own 17-frame group.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace {
using H = __half;
using Frag = _Float16 __attribute__((ext_vector_type(16)));
using Acc = float __attribute__((ext_vector_type(8)));

// Keep the intermediate FP16 roundings of the RGB8 -> [-1,1] -> ImageNet path.
__global__ void extract(const unsigned char* rgb, H* dst, int valid, int h, int w,
                        int y0, int x0, int th, int tw) {
    int p = blockIdx.x * 256 + threadIdx.x;
    if (p >= th * tw) return;
    int t = min(int(blockIdx.y), valid - 1);
    int src = ((t * h + y0 + p / tw) * w + x0 + p % tw) * 3;
    int base = (blockIdx.y * th * tw + p) * 16;
#pragma unroll
    for (int c = 0; c < 16; ++c) {
        H v = __float2half(0.f);
        if (c < 3) {
            H mean = __float2half(c == 0 ? .485f : c == 1 ? .456f : .406f);
            H sd = __float2half(c == 0 ? .229f : c == 1 ? .224f : .225f);
            H u = __float2half(float(rgb[src+c]) / 255.f * 2.f - 1.f);
            H x = __hmul(__hadd(u, __float2half(1.f)), __float2half(.5f));
            v = __float2half(__half2float(__hsub(x, mean)) / __half2float(sd));
        }
        dst[base + c] = v;
    }
}

// Reorder once. A sheet reads only the final temporal slice of these weights.
__global__ void filter(const H* raw, H* packed, int cin, int pitch, int taps, int count) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    int c = i % pitch, tap = i / pitch % taps, o = i / (pitch * taps);
    packed[i] = c < cin ? raw[(o * cin + c) * taps + tap] : __float2half(0.f);
}

__device__ __forceinline__ int reflect(int p, int n) {
    return p < 0 ? -p : p >= n ? n + n - 2 - p : p;
}

// Implicit GEMM: each workgroup computes 64 pixels x 64 output channels.
// At most one tap is staged; never materialize the full 27x unfolded input.
// With K=32, each thread loads a contiguous 16-channel vector for each panel.
template<int K>
__global__ void causal(const Frag* src, const Frag* weights, const float* bias,
                       const H* residual, H* dst, int h, int w, int cin, int cout,
                       int kernel, int ts, int stride) {
#if defined(__gfx1100__)
    constexpr int slices = K / 16;
    __shared__ Frag a[64][slices + 1], b[64][slices + 1];
    const int tid = threadIdx.x, wave = tid / 32, lane = tid % 16, odd = (tid / 16) % 2;
    const int row0 = blockIdx.x * 64, col0 = blockIdx.y * 64;
    const int r = row0 + tid / slices, o = col0 + tid / slices, s = tid % slices;
    const int rh = (wave / 2) * 32, cw = (wave % 2) * 32;
    const int ow = w / stride, pixels = ow * (h / stride), t = blockIdx.z;
    const int pad = stride == 1 ? kernel / 2 : 0;
    const int y = (r / ow) * stride - pad, x = (r % ow) * stride - pad;
    const int area = kernel * kernel, pitch = cin / 16;
    Acc sums[2][2] = {};
    for (int dt = max(0, kernel - 1 - t * ts); dt < kernel; ++dt) {
        int it = t * ts + dt + 1 - kernel;
        for (int xy = 0; xy < area; ++xy) {
            int p = (it * h + reflect(y + xy / kernel, h)) * w + reflect(x + xy % kernel, w);
            int tap = (o * kernel + dt) * area + xy;
            for (int k = 0; k < pitch; k += slices) {
                if (tid < 64 * slices) {
                    a[tid / slices][s] = r < pixels ? src[p * pitch + k + s] : Frag{};
                    b[tid / slices][s] = o < cout ? weights[tap * pitch + k + s] : Frag{};
                }
                __syncthreads();
#pragma unroll
                for (int q = 0; q < slices; ++q) {
                    Frag x0 = a[rh + lane][q], x1 = a[rh + 16 + lane][q];
                    Frag w0 = b[cw + lane][q], w1 = b[cw + 16 + lane][q];
                    sums[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x0, w0, sums[0][0]);
                    sums[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x0, w1, sums[0][1]);
                    sums[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x1, w0, sums[1][0]);
                    sums[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x1, w1, sums[1][1]);
                }
                __syncthreads();
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        int c = col0 + cw + j * 16 + lane;
        if (c >= cout) continue;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                int row = row0 + rh + i * 16 + odd + 2 * u;
                if (row >= pixels) continue;
                int off = (t * pixels + row) * cout + c;
                float v = sums[i][j][u] + bias[c];
                if (residual) v += __half2float(residual[off]);
                dst[off] = __float2half(v);
            }
        }
    }
#endif
}

// Read the raw neighbours, blend Y then X (round after each axis), keep the
// mean half of the posterior and directly form DiT [T,H/2,W/2,24,2,2] rows.
__global__ void stitch(const H* raw, const float* params, float* rows, int tile,
                       int nx, int depth, int th, int tw, int width, int height,
                       int y0, int x0, int oy, int ox, int kh, int kw) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= kh * kw * 24) return;
    int c = i % 24, y = i / (kw * 24), x = i / 24 % kw, t = blockIdx.y;
    int span = depth * th * tw * 48;
    int src = tile * span + ((t * th + y) * tw + x) * 48 + c;
    H v = raw[src];
    if (y < oy) {
        float b = float(y) / oy;
        v = __float2half((1.f-b)*__half2float(raw[src - nx*span + (th-oy)*tw*48]) + b*__half2float(v));
    }
    if (x < ox) {
        float b = float(x) / ox;
        v = __float2half((1.f-b)*__half2float(raw[src - span + (tw-ox)*48]) + b*__half2float(v));
    }
    y += y0; x += x0;
    int row = (t * (height/2) + y/2) * (width/2) + x/2;
    rows[row*96 + c*4 + (y%2)*2 + x%2] = (__half2float(v) - params[c]) * params[24+c];
}
} // namespace

extern "C" int tela_ve_input(const unsigned char* rgb, H* dst, int valid, int depth, int h, int w,
                             int y, int x, int th, int tw) {
    extract<<<dim3((th*tw+255)/256, depth),256>>>(rgb,dst,valid,h,w,y,x,th,tw);
    return int(hipGetLastError());
}
extern "C" int tela_ve_filter(const H* raw, H* packed, int cin, int cout, int kernel) {
    int pitch = cin == 3 ? 16 : cin, taps = kernel*kernel*kernel;
    int count = pitch * cout * taps;
    filter<<<(count+255)/256,256>>>(raw,packed,cin,pitch,taps,count);
    return int(hipGetLastError());
}
extern "C" int tela_ve_conv(const Frag* x, const Frag* w, const float* b, const H* skip, H* out,
                            int depth, int h, int width, int cin, int cout, int kernel, int ts, int stride) {
#ifndef TELA_GFX1100
    return int(hipErrorNotSupported);
#else
    if (cin % 16 || cout % 16 || (kernel != 1 && kernel != 3)) return int(hipErrorInvalidValue);
    dim3 grid(((h/stride)*(width/stride)+63)/64,(cout+63)/64,(depth+ts-1)/ts);
    // 4 wave32s own a 64x64 tile. Stage a 32-channel panel per iteration.
    if (cin % 32 == 0) causal<32><<<grid,128>>>(x,w,b,skip,out,h,width,cin,cout,kernel,ts,stride);
    else causal<16><<<grid,128>>>(x,w,b,skip,out,h,width,cin,cout,kernel,ts,stride);
    return int(hipGetLastError());
#endif
}
extern "C" int tela_ve_stitch(const H* raw, const float* params, float* rows, int tile, int nx, int depth,
                              int keep, int th, int tw, int w, int h, int y, int x, int oy, int ox, int kh, int kw) {
    stitch<<<dim3((kh*kw*24+255)/256,keep),256>>>(raw,params,rows,tile,nx,depth,th,tw,w,h,y,x,oy,ox,kh,kw);
    return int(hipGetLastError());
}
