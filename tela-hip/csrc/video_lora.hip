// External H3 BF16 LoRA branch. Separate from grouped INT4 compensation.
// A and B are [rank,K] and [N,rank]. The two passes share FP32 accumulation
// and round the intermediate to BF16, as in the upstream branch path.
//
// Note: RDNA3 gfx11 WMMA BF16 (v_wmma_f32_16x16x16_bf16) does not implement
// IEEE FP32 accumulation: its internal dot2 aligns products and the
// accumulator on a fixed-point grid and represents opposite-sign terms with
// a borrow (~m instead of -m). Even a single exact product can come back
// 1 ulp away from the exact FP32 value (see ROCm rocjitsu gfx11_dot2.h), which
// mis-rounds BF16 ties against the upstream branch.cu reference. The strict kernels
// therefore accumulate the branch dot products in plain FP32 (products of
// two BF16 values are exact in FP32) and keep the original BF16 rounding
// points: A result BF16, B scaled BF16, then add and round.
#include <hip/hip_runtime.h>
#include <cmath>

namespace {
using BF = unsigned short;
__device__ __forceinline__ BF round_bf16(float x) {
    const unsigned bits=__float_as_uint(x);
    if ((bits & 0x7fffffffu)>0x7f800000u) return BF((bits>>16)|0x40u);
    const unsigned hi=bits>>16, lo=bits&0xffffu;
    return BF(hi+unsigned(lo>0x8000u || (lo==0x8000u && (hi&1u))));
}
__device__ __forceinline__ float widen(BF x) {
    return __uint_as_float(unsigned(x)<<16);
}

// Output[r][c] = sum_k input[r][k] * w[c][k]. w is [N][K] BF16 (rows of the
// branch weight matrix). 64x64 output tile; K in 32-wide steps; each thread
// owns a 4x4 sub-tile and accumulates strictly in increasing k order.
template<bool FloatInput, bool Add, bool FloatOutput, bool Trace=false>
__global__ __launch_bounds__(256) void branch_mm(
    const void* __restrict__ input, const unsigned short* __restrict__ w,
    void* __restrict__ output, int m, int n, int k, float scale) {
    __shared__ float xs[64][33];
    __shared__ float ws[64][33];
    const int t=threadIdx.x;
    const int row0=blockIdx.y*64, col0=blockIdx.x*64;
    const int ty=t>>4, tx=t&15;
    float acc[4][4]={};
    for (int k0=0; k0<k; k0+=32) {
        for (int idx=t; idx<64*32; idx+=256) {
            const int rr=idx>>5, kk=idx&31, col=k0+kk;
            float xv=0.f;
            const int gr=row0+rr;
            if (gr<m) {
                if constexpr (FloatInput) {
                    // Refiner tensors contain BF16 values widened to float:
                    // truncate to the BF16 bits exactly as the WMMA fragment
                    // load did, so only the top 16 bits participate.
                    const float f=static_cast<const float*>(input)[size_t(gr)*k+col];
                    xv=__uint_as_float(__float_as_uint(f) & 0xffff0000u);
                } else {
                    xv=widen(static_cast<const unsigned short*>(input)[size_t(gr)*k+col]);
                }
            }
            xs[rr][kk]=xv;
            const int gc=col0+rr;
            ws[rr][kk]=gc<n ? widen(w[size_t(gc)*k+col]) : 0.f;
        }
        __syncthreads();
        const int r0=4*ty, c0=4*tx;
#pragma unroll 8
        for (int kk=0; kk<32; ++kk) {
            const float wv0=ws[c0+0][kk], wv1=ws[c0+1][kk], wv2=ws[c0+2][kk], wv3=ws[c0+3][kk];
#pragma unroll
            for (int i=0; i<4; ++i) {
                const float xv=xs[r0+i][kk];
                // Products of two BF16 values are exact in FP32, so this
                // matches exact IEEE mul+add as well as fmaf.
                acc[i][0]=fmaf(xv,wv0,acc[i][0]);
                acc[i][1]=fmaf(xv,wv1,acc[i][1]);
                acc[i][2]=fmaf(xv,wv2,acc[i][2]);
                acc[i][3]=fmaf(xv,wv3,acc[i][3]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i=0; i<4; ++i) {
        const int r=row0+4*ty+i;
        if (r>=m) continue;
#pragma unroll
        for (int j=0; j<4; ++j) {
            const int col=col0+4*tx+j;
            if (col>=n) continue;
            const size_t ix=size_t(r)*n+col;
            const float sum=acc[i][j]*scale;
            const BF delta=round_bf16(sum);
            if constexpr (Trace) {
                static_cast<uint2*>(output)[ix]=make_uint2(__float_as_uint(sum),delta);
                continue;
            }
            if constexpr (!Add) static_cast<BF*>(output)[ix]=delta;
            else if constexpr (FloatOutput) {
                auto& y=static_cast<float*>(output)[ix];
                y=widen(round_bf16(y+widen(delta)));
            } else {
                auto& y=static_cast<BF*>(output)[ix];
                y=round_bf16(widen(y)+widen(delta));
            }
        }
    }
}

// DiT-only candidates. A lane loads eight consecutive BF16 values; keep
// each adjacent pair packed through LDS, then consume even K before odd K.
// The XOR separates the two/four K panels written by each wave into
// disjoint LDS banks. Neighbouring lanes own neighbouring output columns.
template<int Side, bool Add>
__global__ __launch_bounds__(256) void branch_vector(
    const BF* __restrict__ x, const BF* __restrict__ w, BF* __restrict__ y,
    int m, int n, int k, float scale) {
    static_assert(Side == 64 || Side == 128);
    constexpr int Depth = 2048 / Side, Micro = Side / 16, Lanes = Depth / 8;
    __shared__ unsigned xs[Depth/2][Side], ws[Depth/2][Side];
    const int t = threadIdx.x, rr = t / Lanes, vec = t % Lanes;
    const int first = blockIdx.y * Side, base = blockIdx.x * Side;
    const int row = first + rr, col = base + rr;
    const int bank = rr ^ (vec * (32 / Lanes));
    const int ty = t / 16, tx = t % 16;
    float sum[Micro][Micro] = {};
    for (int start = 0; start < k; start += Depth) {
        const int off = start + vec * 8;
        const uint4 a = row < m ? *reinterpret_cast<const uint4*>(x + size_t(row)*k + off) : uint4{};
        const uint4 b = col < n ? *reinterpret_cast<const uint4*>(w + size_t(col)*k + off) : uint4{};
        const unsigned av[] = {a.x,a.y,a.z,a.w}, bv[] = {b.x,b.y,b.z,b.w};
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            xs[vec*4+h][bank] = av[h];
            ws[vec*4+h][bank] = bv[h];
        }
        __syncthreads();
#pragma unroll 2
        for (int h = 0; h < Depth/2; ++h) {
            const int mask = (h / 4) * (32 / Lanes);
            unsigned left[Micro], right[Micro];
#pragma unroll
            for (int i = 0; i < Micro; ++i) {
                left[i] = xs[h][(ty+16*i)^mask];
                right[i] = ws[h][(tx+16*i)^mask];
            }
#pragma unroll
            for (int half = 0; half < 2; ++half) {
#pragma unroll
                for (int i = 0; i < Micro; ++i) {
                    const float xv = widen(BF(left[i] >> (16*half)));
#pragma unroll
                    for (int j = 0; j < Micro; ++j) {
                        const float wv = widen(BF(right[j] >> (16*half)));
                        sum[i][j] = fmaf(xv,wv,sum[i][j]);
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < Micro; ++i) {
        const int r = first + ty + 16*i;
        if (r >= m) continue;
#pragma unroll
        for (int j = 0; j < Micro; ++j) {
            const int c = base + tx + 16*j;
            if (c >= n) continue;
            const size_t idx = size_t(r)*n + c;
            const BF delta = round_bf16(sum[i][j]*scale);
            if constexpr (Add) y[idx] = round_bf16(widen(y[idx])+widen(delta));
            else y[idx] = delta;
        }
    }
}

// Explicit approximate DiT path. The token refiner and strict kernels stay
// ordered. All matrices are padded to multiples of 64 columns and 32 K.
// Replicate A/B across half-waves in LDS. Each wave produces a 32x32 tile.
using Frag = short __attribute__((ext_vector_type(16)));
using Acc = float __attribute__((ext_vector_type(8)));
// Keep the arithmetic independent of staging. Only these LDS panels are
// shared by waves. No other workgroup reads or modifies the inputs here.
template<bool Add, int Schedule>
__global__ __launch_bounds__(128) void branch_wmma(
        const Frag* __restrict__ x, const Frag* __restrict__ w,
        BF* __restrict__ y, int m, int n, int k, float scale) {
#if defined(__gfx1100__)
    constexpr int Banks=Schedule==2 ? 2 : 1;
    constexpr int Pitch=Schedule==2 ? 2 : 3;
    __shared__ Frag a[Banks][64][Pitch], b[Banks][64][Pitch];
    const int t=threadIdx.x, lane=t%16, wave=t/32;
    const int row0=blockIdx.y*64, col0=blockIdx.x*64;
    const int row=row0+t/2, col=col0+t/2;
    const int fr=(wave/2)*32, fc=(wave%2)*32;
    Acc acc[2][2]={};
    const int f=t%2, slices=k/16;
    const size_t xi=size_t(min(row,m-1))*slices+f;
    const size_t wi=size_t(col)*slices+f;
    if constexpr (Schedule==2) {
        a[0][t/2][f^((t/4)&1)]=x[xi];
        b[0][t/2][f^((t/4)&1)]=w[wi];
        __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
    }
    for (int p=0;p<slices;p+=2) {
        const int bank=Schedule==2 ? (p/2)&1 : 0;
        Frag next_x, next_w;
        if constexpr (Schedule==2) {
            // No redundant read at the end of short K=128/384 up projections.
            if (p+2<slices) {
                next_x=x[xi+p+2];
                next_w=w[wi+p+2];
                __builtin_amdgcn_sched_barrier(0);
            }
        } else {
            a[0][t/2][f]=row<m ? x[size_t(row)*slices+p+f] : Frag{};
            b[0][t/2][f]=w[wi+p];
            if constexpr (Schedule==0) __syncthreads();
            else __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
        }
#pragma unroll
        for(int j=0;j<2;++j) {
            const int slot=Schedule==2 ? (j^((lane/2)&1)) : j;
            const Frag x0=a[bank][fr+lane][slot],x1=a[bank][fr+16+lane][slot];
            const Frag w0=b[bank][fc+lane][slot],w1=b[bank][fc+16+lane][slot];
            acc[0][0]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x0,w0,acc[0][0]);
            acc[0][1]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x0,w1,acc[0][1]);
            acc[1][0]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x1,w0,acc[1][0]);
            acc[1][1]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x1,w1,acc[1][1]);
        }
        if constexpr (Schedule==2) {
            __builtin_amdgcn_sched_barrier(0);
            if (p+2<slices) {
                a[bank^1][t/2][f^((t/4)&1)]=next_x;
                b[bank^1][t/2][f^((t/4)&1)]=next_w;
                __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
            }
        } else if constexpr (Schedule==1) __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
        else __syncthreads();
    }
#pragma unroll
    for(int i=0;i<2;++i) {
#pragma unroll
        for(int j=0;j<2;++j) {
#pragma unroll
            for(int d=0;d<8;++d) {
                const int r=row0+fr+16*i+2*d+(t/16)%2;
                if (r>=m) continue;
                const size_t ix=size_t(r)*n+col0+fc+16*j+lane;
                const BF delta=round_bf16(acc[i][j][d]*scale);
                if constexpr (Add) y[ix]=round_bf16(widen(y[ix])+widen(delta));
                else y[ix]=delta;
            }
        }
    }
#endif
}

template<int Schedule>
int launch_wmma(const void* x,const void* a,const void* b,void* y,void* mid,
                int m,int n,int k,int rank,float scale) {
    const auto* in=static_cast<const Frag*>(x);
    branch_wmma<false,Schedule><<<dim3(rank/64,(m+63)/64),128>>>(in,static_cast<const Frag*>(a),static_cast<BF*>(mid),m,rank,k,1.f);
    const auto rc=hipGetLastError();
    if(rc!=hipSuccess) return int(rc);
    branch_wmma<true,Schedule><<<dim3(n/64,(m+63)/64),128>>>(static_cast<const Frag*>(mid),static_cast<const Frag*>(b),static_cast<BF*>(y),m,n,rank,scale);
    return int(hipGetLastError());
}

template<int Side>
int launch_vector(const void* x, const void* a, const void* b, void* y, void* mid,
                  int m, int n, int k, int rank, float scale) {
    const int rows = (m+Side-1)/Side;
    auto* tmp = static_cast<BF*>(mid);
    branch_vector<Side,false><<<dim3((rank+Side-1)/Side,rows),256>>>(
        static_cast<const BF*>(x),static_cast<const BF*>(a),tmp,m,rank,k,1.f);
    const auto rc = hipGetLastError();
    if (rc != hipSuccess) return int(rc);
    branch_vector<Side,true><<<dim3((n+Side-1)/Side,rows),256>>>(
        tmp,static_cast<const BF*>(b),static_cast<BF*>(y),m,n,rank,scale);
    return int(hipGetLastError());
}
}

extern "C" int tela_video_lora(const void* x,const void* a,const void* b,void* y,void* mid,
                                int m,int n,int k,int rank,float scale,int widened,int tile) {
#ifndef TELA_GFX1100
    return int(hipErrorNotSupported);
#else
    if (!x || !a || !b || !y || !mid || x==y || x==mid || mid==y || a==mid || b==mid ||
        a==y || b==y || m<1 || m>65535 || n<64 || n>28672 || n%64 || k<32 || k>14336 || k%32 ||
        rank<64 || rank>384 || rank%64 || !std::isfinite(scale) || (widened!=0 && widened!=1))
        return int(hipErrorInvalidValue);
    if (tile != 0 && (widened || (tile != 64 && tile != 128 && (tile < 16 || tile > 18)) ||
        ((uintptr_t(x)|uintptr_t(a)|uintptr_t(b)|uintptr_t(mid)) & 15u))) return int(hipErrorInvalidValue);
    if (scale==0.f) return 0;
    if (tile>=16 && tile<=18) {
        if ((uintptr_t(x)|uintptr_t(a)|uintptr_t(b)|uintptr_t(mid)) & 31u) return int(hipErrorInvalidValue);
        if (tile==18) return launch_wmma<2>(x,a,b,y,mid,m,n,k,rank,scale);
        if (tile==17) return launch_wmma<1>(x,a,b,y,mid,m,n,k,rank,scale);
        return launch_wmma<0>(x,a,b,y,mid,m,n,k,rank,scale);
    }
    if (tile==64) return launch_vector<64>(x,a,b,y,mid,m,n,k,rank,scale);
    if (tile==128) return launch_vector<128>(x,a,b,y,mid,m,n,k,rank,scale);
    const dim3 down((rank+63)/64,(m+63)/64), up((n+63)/64,(m+63)/64);
    if(widened) branch_mm<true,false,false><<<down,256>>>(x,static_cast<const unsigned short*>(a),mid,m,rank,k,1.f);
    else branch_mm<false,false,false><<<down,256>>>(x,static_cast<const unsigned short*>(a),mid,m,rank,k,1.f);
    const auto rc=hipGetLastError();
    if(rc!=hipSuccess) return int(rc);
    if(widened) branch_mm<false,true,true><<<up,256>>>(mid,static_cast<const unsigned short*>(b),y,m,n,rank,scale);
    else branch_mm<false,true,false><<<up,256>>>(mid,static_cast<const unsigned short*>(b),y,m,n,rank,scale);
    return int(hipGetLastError());
#endif
}

// Fixed synthetic test only. Capture the FP32 accumulator and the two
// bytes that would have been written to the intermediate matrix.
extern "C" int tela_video_lora_trace(const void* x, const void* a, void* out, int wide) {
#ifndef TELA_GFX1100
    return int(hipErrorNotSupported);
#else
    const auto* w=static_cast<const unsigned short*>(a);
    const dim3 grid((384+63)/64,(17+63)/64);
    if(wide) branch_mm<true,false,false,true><<<grid,256>>>(x,w,out,17,384,96,1.f);
    else branch_mm<false,false,false,true><<<grid,256>>>(x,w,out,17,384,96,1.f);
    return int(hipGetLastError());
#endif
}
