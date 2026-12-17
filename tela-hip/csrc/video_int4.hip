// H3 video Linear: grouped signed nibbles and checkpoint-provided residual.
// The Walsh transform here is Sylvester, distinct from the image ConvRot H4.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace {
using BF = __hip_bfloat16;
__device__ inline float bf(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ inline float scale(float peak) {
    return __half2float(__float2half_rn(fminf(65504.f, fmaxf(peak / 127.f, 1.e-7f))));
}
__device__ inline int quant(float x, float step) {
    return int(fminf(127.f, fmaxf(-127.f, nearbyintf(x / step))));
}

// One CTA per (row, group). The independent validation path directly forms
// each Walsh coefficient from the parity of the row and column indices.
template<bool Direct>
__global__ void prepare(const BF* x, const BF* smooth, int8_t* q, float* sx, int k) {
    __shared__ float values[256], peak[256];
    int t = threadIdx.x, g = blockDim.x, base = blockIdx.x * g;
    values[t] = __bfloat162float(x[base + t]) / __bfloat162float(smooth[(base + t) % k]);
    __syncthreads();
    float v = 0.f;
    if constexpr (Direct) {
        double sum = 0.;
        for (int j=0; j<g; ++j) sum += (__popc(t & j) & 1) ? -double(values[j]) : double(values[j]);
        v = float(sum);
    } else {
        for (int step=1; step<g; step*=2) {
            if (t < g/2) {
                int i = (t / step) * 2 * step + t % step;
                float a = values[i], b = values[i+step];
                values[i] = a + b;
                values[i+step] = a - b;
            }
            __syncthreads();
        }
        v = values[t];
    }
    v *= rsqrtf(float(g));
    peak[t] = fabsf(v);
    __syncthreads();
    for (int stride=g/2; stride; stride/=2) {
        if (t < stride) peak[t] = fmaxf(peak[t],peak[t+stride]);
        __syncthreads();
    }
    float s = scale(peak[0]);
    q[base+t] = int8_t(quant(v,s));
    if (t==0) sx[blockIdx.x] = s;
}

// Fold the smoothing into the down projection before its BF16 rounding.
__global__ void low_rank(const BF* x, const BF* down, const BF* smooth, float* tmp, int k, int rank) {
    int t = threadIdx.x;
    __shared__ float dot[256];
    float sum = 0.f;
    for (int j=t; j<k; j+=256) {
        float w = bf(__bfloat162float(down[blockIdx.x*k+j]) / __bfloat162float(smooth[j]));
        sum = fmaf(w,__bfloat162float(x[blockIdx.y*k+j]),sum);
    }
    dot[t]=sum;
    __syncthreads();
    for(int stride=128; stride; stride/=2) {
        if(t<stride) dot[t]+=dot[t+stride];
        __syncthreads();
    }
    if(t==0) tmp[blockIdx.y*rank+blockIdx.x]=bf(dot[0]);
}

// Each lane owns eight consecutive channels, so the first three Walsh
// butterflies are local. The next five exchange one register per channel
// within the wave. Keep the same +/- order and FP16 scale as prepare<false>.
// Test layouts 1/2 store Q in the order consumed by the 128x128 WMMA
// tiles. Layout 2 also makes each group's activation scales contiguous.
template<int Layout>
__global__ void prepare256(const BF* x, const BF* smooth, int8_t* q, float* sx, int k, int count, int m) {
    const int lane = threadIdx.x & 31;
    const int group = blockIdx.x * 4 + threadIdx.x / 32;
    if (group >= count) return;
    const int base = group * 256 + lane * 8;
    const int channel = base % k;
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = __bfloat162float(x[base + j]) / __bfloat162float(smooth[channel + j]);
    }
#pragma unroll
    for (int d = 1; d < 8; d *= 2) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (!(j & d)) {
                const float a = v[j], b = v[j + d];
                v[j] = a + b;
                v[j + d] = a - b;
            }
        }
    }
    float peak = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            const float other = __shfl_xor_sync(0xffffffffffffffffull, v[j], d, 32);
            v[j] = (lane & d) ? other - v[j] : v[j] + other;
        }
        v[j] *= 1.f / 16.f;
        peak = fmaxf(peak, fabsf(v[j]));
    }
#pragma unroll
    for (int d = 16; d; d /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffffffffffull, peak, d, 32));
    const float step = scale(peak);
    using Bytes = int8_t __attribute__((ext_vector_type(8)));
    Bytes out;
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = int8_t(quant(v[j], step));
    int dst = base, scale_dst = group;
    if constexpr (Layout != 0) {
        const int row = base / k, first = row & ~127;
        const int height = min(128, m - first);
        // No padding between groups or at the last partial row tile.
        dst = first * k + (channel & ~31) * height + (row - first) * 32 + (channel & 31);
        if constexpr (Layout == 2)
            scale_dst = first * (k / 256) + (channel / 256) * height + row - first;
    }
    *reinterpret_cast<Bytes*>(q + dst) = out;
    if (!lane) sx[scale_dst] = step;
}

// Reuse one smoothed coefficient for four input rows. Reduce across the
// eight waves first (strides 128,64,32), then within a wave (16..1) to
// match the exact addition tree of the original 256-thread reduction.
__global__ void low_rank4(const BF* x, const BF* down, const BF* smooth,
                           float* tmp, int m, int k, int rank) {
    const int t = threadIdx.x, row = blockIdx.y * 4;
    __shared__ float dot[4][256];
    float sum[4] = {};
    for (int j = t; j < k; j += 256) {
        const float w = bf(__bfloat162float(down[blockIdx.x * k + j]) / __bfloat162float(smooth[j]));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row + i < m) sum[i] = fmaf(w, __bfloat162float(x[(row + i) * k + j]), sum[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) dot[i][t] = sum[i];
    __syncthreads();
    // One wave per row. All 32 lanes participate in the shuffle chain.
    const int i = t / 32, lane = t & 31;
    if (i >= 4 || row + i >= m) return;
    const float* d = dot[i] + lane;
    const float v0 = (d[0] + d[128]) + (d[64] + d[192]);
    const float v1 = (d[32] + d[160]) + (d[96] + d[224]);
    float value = v0 + v1;
#pragma unroll
    for (int stride = 16; stride; stride /= 2)
        value += __shfl_down_sync(0xffffffffffffffffull, value, stride, 32);
    if (!lane) tmp[(row + i) * rank + blockIdx.x] = bf(value);
}

// Stage BF16-smoothed coefficients in the unused output allocation. The
// default stream orders this kernel, the down projection and the final GEMM.
// This uses the same division and BF16 rounding as low_rank4.
__global__ void fold_down(const BF* __restrict__ down, const BF* __restrict__ smooth,
                          BF* __restrict__ folded, int k, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        folded[i] = __float2bfloat16(__bfloat162float(down[i]) / __bfloat162float(smooth[i % k]));
    }
}

// On the fast path the down matrix stays in its original allocation.
// Every lane is the sole reader and writer of its coefficient. Keep the
// division and BF16 rounding identical to fold_down, including short tails.
__global__ void smooth_in_place(BF* down,const BF* smooth,int k,int count){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count)down[i]=__float2bfloat16(__bfloat162float(down[i])/__bfloat162float(smooth[i%k]));
}

// A 4x4 outer product per thread. Each activation and folded coefficient
// participates in four dot products. The original 256-lane reduction tree
// is kept for each component, including the final BF16 conversion.
__global__ __launch_bounds__(256) void low_rank_4x4(
        const BF* __restrict__ x, const BF* __restrict__ folded, float* __restrict__ tmp,
        int m, int k, int rank) {
    const int t = threadIdx.x, first_r = blockIdx.y * 4, first_c = blockIdx.x * 4;
    __shared__ float dot[16][256];
    float sums[4][4] = {};
    for (int j = t; j < k; j += 256) {
        float w[4], a[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = __bfloat162float(folded[(first_c + i) * k + j]);
            a[i] = __bfloat162float(x[min(first_r + i, m - 1) * k + j]);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int c = 0; c < 4; ++c) sums[r][c] = fmaf(w[c], a[r], sums[r][c]);
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int c = 0; c < 4; ++c) dot[r * 4 + c][t] = sums[r][c];
    }
    __syncthreads();
    const int lane = t % 32;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int cell = t / 32 + 8 * i;
        const float* d = dot[cell] + lane;
        const float a = (d[0] + d[128]) + (d[64] + d[192]);
        const float b = (d[32] + d[160]) + (d[96] + d[224]);
        float value = a + b;
#pragma unroll
        for (int step = 16; step; step /= 2)
            value += __shfl_down_sync(0xffffffffffffffffull, value, step, 32);
        const int r = first_r + cell / 4;
        if (!lane && r < m) tmp[r * rank + first_c + cell % 4] = bf(value);
    }
}

// One wave per output. Integer accumulators are reset at each group boundary.
__global__ void project(const int8_t* q, const float* sx, const uint8_t* w, const __half* sw,
                        const float* tmp, const BF* up, BF* y, int n, int k, int group, int rank) {
    int lane=threadIdx.x%32, out=blockIdx.x*4+threadIdx.x/32, row=blockIdx.y;
    if (out>=n) return;
    float sum=0.f;
    for(int g=0;g<k/group;++g) {
        int dot=0;
        for(int j=2*lane; j<group; j+=64) {
            int i=g*group+j;
            unsigned packed=w[(out*k+i)/2];
            int even=int((packed & 15)^8)-8, odd=int((packed>>4)^8)-8;
            dot += int(q[row*k+i])*even + int(q[row*k+i+1])*odd;
        }
        for(int delta=16;delta;delta/=2) dot+=__shfl_xor_sync(0xffffffffffffffffull,dot,delta,32);
        if(lane==0) sum = fmaf(float(dot), sx[row*(k/group)+g]*__half2float(sw[out*(k/group)+g]), sum);
    }
    if(lane==0) {
        for(int r=0;r<rank;++r) sum=fmaf(tmp[row*rank+r],__bfloat162float(up[out*rank+r]),sum);
        y[row*n+out]=__float2bfloat16(sum);
    }
}

// Slow device-side oracle: scalar nibble decoding, double sums and independent
// down/up accumulation. Use a small output slice for validation only.
__global__ void direct(const BF* x, const BF* smooth, const BF* down, const BF* up,
                       const int8_t* q, const float* sx, const uint8_t* w, const __half* sw,
                       BF* y, int n, int k, int group, int rank) {
    int o=blockIdx.x*blockDim.x+threadIdx.x, row=blockIdx.y;
    if(o>=n) return;
    double sum=0.;
    for(int g=0;g<k/group;++g) {
        int dot=0;
        for(int j=g*group;j<(g+1)*group;++j) {
            int nib=(w[o*(k/2)+j/2] >> (4*(j%2))) & 15;
            dot+=int(q[row*k+j])*(nib>=8?nib-16:nib);
        }
        sum+=double(dot)*sx[row*(k/group)+g]*__half2float(sw[o*(k/group)+g]);
    }
    for(int r=0;r<rank;++r) {
        double d=0.;
        for(int j=0;j<k;++j) {
            float b=bf(__bfloat162float(down[r*k+j])/__bfloat162float(smooth[j]));
            d+=double(__bfloat162float(x[row*k+j]))*b;
        }
        sum+=double(bf(float(d)))*__bfloat162float(up[o*rank+r]);
    }
    y[row*n+o]=__float2bfloat16(float(sum));
}
}

extern "C" int tela_video_wmma(const int8_t*,const float*,const uint8_t*,const __half*,const float*,const BF*,BF*,int,int,int,int,int);
extern "C" int tela_video_pipeline(const int8_t*,const float*,const uint8_t*,const __half*,const float*,const BF*,BF*,int,int,int,int,int);
extern "C" int tela_video_wide(const int8_t*,const float*,const uint8_t*,const __half*,const float*,const BF*,BF*,int,int,int,int,int,int);

extern "C" int tela_video_smooth_down(BF* down, const BF* smooth, int k, int rank){
    if(!down || !smooth || down==smooth || k<64 || k>14336 || k%64 || rank<8 || rank>64 || rank%8)
        return int(hipErrorInvalidValue);
    smooth_in_place<<<(rank*k+255)/256,256>>>(down,smooth,k,rank*k);
    return int(hipGetLastError());
}

// Optional caller-owned events mark stage boundaries on the default stream.
// Render calls pass nullptr and never wait or allocate here.
extern "C" int tela_video_int4(const BF* x, const uint8_t* w, const __half* sw, const BF* smooth,
                               const BF* down, const BF* up, int8_t* q, float* sx, float* tmp, BF* y,
                               int m, int n, int k, int group, int rank, int mode, int folded, int packed_scales, const hipEvent_t* events) {
    // 0 = original scales, 1/2 = identical packed weights, different LDS staging.
    if(packed_scales<0 || packed_scales>2) return int(hipErrorInvalidValue);
    if(packed_scales && (!folded || mode!=9 || n%128))return int(hipErrorInvalidValue);
    if(folded && (mode<6 || mode>9 || rank%4))return int(hipErrorInvalidValue);
    if (mode == 1) {
        prepare<true><<<m*(k/group),group>>>(x,smooth,q,sx,k);
        int rc = hipGetLastError();
        if (rc) return rc;
        direct<<<dim3((n+63)/64,m),64>>>(x,smooth,down,up,q,sx,w,sw,y,n,k,group,rank);
        return int(hipGetLastError());
    }
    if (mode < 0 || mode > 9 || (mode >= 8 && (group != 256 || k % 256 || rank % 4)))
        return int(hipErrorInvalidValue);
    const bool pipeline = mode >= 3 && mode <= 9;
    int rc = events ? hipEventRecord(events[0], nullptr) : 0;
    if (rc) return rc;
    if (pipeline && group == 256) {
        const int count = m * (k / group);
        if (mode == 8) prepare256<1><<<(count+3)/4,128>>>(x,smooth,q,sx,k,count,m);
        else if (mode == 9) prepare256<2><<<(count+3)/4,128>>>(x,smooth,q,sx,k,count,m);
        else prepare256<0><<<(count+3)/4,128>>>(x,smooth,q,sx,k,count,m);
    } else {
        prepare<false><<<m*(k/group),group>>>(x,smooth,q,sx,k);
    }
    rc = hipGetLastError();
    if (rc) return rc;
    if (events && (rc = hipEventRecord(events[1], nullptr))) return rc;
    // y is BF16 [m,n]. Short tails use the original down kernel when
    // [rank,k] cannot fit, including output slices in numerical probes.
    if (folded) {
        low_rank_4x4<<<dim3(rank/4,(m+3)/4),256>>>(x,down,tmp,m,k,rank);
    } else if (mode >= 6 && rank % 4 == 0 && size_t(m) * n >= size_t(rank) * k) {
        fold_down<<<(rank*k+255)/256,256>>>(down,smooth,y,k,rank*k);
        rc = hipGetLastError();
        if (rc) return rc;
        low_rank_4x4<<<dim3(rank/4,(m+3)/4),256>>>(x,y,tmp,m,k,rank);
    } else if (pipeline) {
        low_rank4<<<dim3(rank,(m+3)/4),256>>>(x,down,smooth,tmp,m,k,rank);
    } else {
        low_rank<<<dim3(rank,m),256>>>(x,down,smooth,tmp,k,rank);
    }
    rc = hipGetLastError();
    if (rc) return rc;
    if (events && (rc = hipEventRecord(events[2], nullptr))) return rc;
    if (mode == 2) {
        project<<<dim3((n+3)/4,m),128>>>(q,sx,w,sw,tmp,up,y,n,k,group,rank);
        rc = hipGetLastError();
    } else if (mode >= 4 && mode <= 9) {
        rc = tela_video_wide(q,sx,w,sw,tmp,up,y,m,n,k,group,rank,packed_scales ? 4 + packed_scales : mode >= 7 ? mode - 5 : int(mode != 4));
    } else if (pipeline) {
        rc = tela_video_pipeline(q,sx,w,sw,tmp,up,y,m,n,k,group,rank);
    } else {
        rc = tela_video_wmma(q,sx,w,sw,tmp,up,y,m,n,k,group,rank);
    }
    if (rc) return rc;
    return events ? int(hipEventRecord(events[3], nullptr)) : 0;
}
