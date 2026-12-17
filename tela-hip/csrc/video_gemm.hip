// 8 wave32 fragments per 64x64 output tile. Keep codes packed in VRAM and
// unpack a K=64 panel at a time. Scales change at every group boundary.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <rocwmma/rocwmma.hpp>
using namespace rocwmma;
namespace {
using BF=__hip_bfloat16;
__device__ inline unsigned expand4(unsigned p) {
    unsigned v = (p & 15u) | ((p & 240u) << 4) | ((p & 3840u) << 8) | ((p & 61440u) << 12);
    return v | (((v & 0x08080808u) >> 3) * 0xf0u);
}
__global__ __launch_bounds__(256) void grouped(const int8_t* x,const float* sx,const uint8_t* w,
        const __half* sw,const float* tmp,const BF* up,BF* y,int m,int n,int k,int group,int rank) {
    __shared__ __align__(16) int8_t a[64][80], b[64][80];
    __shared__ __align__(16) int32_t tile[64][64];
    const int tid=threadIdx.x, wave=tid/32, r0=64*blockIdx.y, c0=64*blockIdx.x;
    const int fr=(wave/2)*16,fc=(wave%2)*32;
    const int local=tid/4, col=tid%4*16, groups=k/group;
    float acc[16]={};
    for(int g=0;g<groups;++g){
        fragment<accumulator,16,16,16,int32_t> lo,hi;
        fill_fragment(lo,0);fill_fragment(hi,0);
        for(int t=g*group;t<(g+1)*group;t+=64){
            uint4 xv={}; uint2 p={};
            if(r0+local<m) xv=*reinterpret_cast<const uint4*>(x+size_t(r0+local)*k+t+col);
            if(c0+local<n) p=*reinterpret_cast<const uint2*>(w+(size_t(c0+local)*k+t+col)/2);
            *reinterpret_cast<uint4*>(&a[local][col])=xv;
            *reinterpret_cast<uint4*>(&b[local][col])=make_uint4(expand4(p.x),expand4(p.x>>16),expand4(p.y),expand4(p.y>>16));
            __syncthreads();
#pragma unroll
            for(int j=0;j<64;j+=16){
                fragment<matrix_a,16,16,16,int8_t,row_major> lhs;
                fragment<matrix_b,16,16,16,int8_t,col_major> rhs0,rhs1;
                load_matrix_sync(lhs,&a[fr][j],80);
                load_matrix_sync(rhs0,&b[fc][j],80);
                load_matrix_sync(rhs1,&b[fc+16][j],80);
                mma_sync(lo,lhs,rhs0,lo);mma_sync(hi,lhs,rhs1,hi);
            }
            __syncthreads();
        }
        store_matrix_sync(&tile[fr][fc],lo,64,mem_row_major);
        store_matrix_sync(&tile[fr][fc+16],hi,64,mem_row_major);
        __syncthreads();
        const int c=c0+tid%64;
        float ws=c<n ? __half2float(sw[c*groups+g]) : 0.f;
#pragma unroll
        for(int i=0;i<16;++i){
            int r=tid/64+4*i;
            if(r0+r<m) acc[i]=fmaf(float(tile[r][tid%64]),sx[(r0+r)*groups+g]*ws,acc[i]);
        }
        __syncthreads();
    }
    const int c=c0+tid%64;
    if(c>=n) return;
    for(int j=0;j<rank;++j){
        const float u=__bfloat162float(up[c*rank+j]);
#pragma unroll
        for(int i=0;i<16;++i){
            int r=r0+tid/64+4*i;
            if(r<m) acc[i]=fmaf(tmp[r*rank+j],u,acc[i]);
        }
    }
#pragma unroll
    for(int i=0;i<16;++i){
        int r=r0+tid/64+4*i;
        if(r<m) y[r*n+c]=__float2bfloat16(acc[i]);
    }
}
}
extern "C" int tela_video_wmma(const int8_t* x,const float* sx,const uint8_t* w,const __half* sw,
        const float* tmp,const BF* up,BF* y,int m,int n,int k,int group,int rank){
    grouped<<<dim3((n+63)/64,(m+63)/64),256>>>(x,sx,w,sw,tmp,up,y,m,n,k,group,rank);
    return int(hipGetLastError());
}

namespace {
// gfx1100 wave32: lane l owns column l%16 and rows 2*i+l/16 in a
// 16x16 accumulator. Keep two adjacent fragments in registers, including
// the group dequantization, without a 64x64 INT32 staging tile.
using V16 = int __attribute__((ext_vector_type(4)));
using I8 = int __attribute__((ext_vector_type(8)));
constexpr int Depth = 64;
constexpr int Side = 64;
constexpr int Pitch = Depth / 16 + 1;
struct Panel {
    V16 a[Side][Pitch];
    V16 b[Side][Pitch];
};
struct PackedPair {
    V16 a;
    uint2 b;
};

__device__ __forceinline__ PackedPair fetch(const int8_t* a, const uint8_t* b,
                                             int m, int n, int k, int start) {
    const int t = threadIdx.x;
    const int row = blockIdx.y * Side + t / 4;
    const int col = blockIdx.x * Side + t / 4;
    const int p = start + (t % 4) * 16;
    PackedPair pair{};
    if (row < m) pair.a = *reinterpret_cast<const V16*>(a + size_t(row) * k + p);
    if (col < n) pair.b = *reinterpret_cast<const uint2*>(b + (size_t(col) * k + p) / 2);
    return pair;
}

#if defined(__gfx1100__)
// Each byte's low nibble maps to [0x78,0x87] without carry into its
// neighbour. XOR maps those bytes to [0..7, -8..-1] as signed INT8.
__device__ __forceinline__ unsigned sign_nibbles(unsigned p) {
    return ((p & 0x0f0f0f0fu) + 0x78787878u) ^ 0x78787878u;
}
__device__ __forceinline__ void expand8(unsigned p, unsigned& first, unsigned& last) {
    const unsigned even = sign_nibbles(p), odd = sign_nibbles(p >> 4);
    // V_PERM source bytes 0..3 come from even and 4..7 from odd.
    first = __builtin_amdgcn_perm(odd, even, 0x05010400u);
    last = __builtin_amdgcn_perm(odd, even, 0x07030602u);
}
#endif

__device__ __forceinline__ void commit(Panel& bank, PackedPair pair) {
    const int row = threadIdx.x / 4, slot = threadIdx.x % 4;
    const unsigned x = pair.b.x, y = pair.b.y;
    bank.a[row][slot] = pair.a;
#if defined(__gfx1100__)
    unsigned a0, a1, b0, b1;
    expand8(x, a0, a1);
    expand8(y, b0, b1);
    bank.b[row][slot] = V16{int(a0), int(a1), int(b0), int(b1)};
#else
    bank.b[row][slot] = V16{int(expand4(x)), int(expand4(x >> 16)),
                              int(expand4(y)), int(expand4(y >> 16))};
#endif
}

__global__ __launch_bounds__(256) void grouped_pipeline(
        const int8_t* __restrict__ x, const float* __restrict__ sx, const uint8_t* __restrict__ w,
        const __half* __restrict__ sw, const float* __restrict__ tmp, const BF* __restrict__ up,
        BF* __restrict__ y, int m, int n, int k, int group, int rank) {
#if defined(__gfx1100__)
    __shared__ Panel panels[2];
    const int tid = threadIdx.x, wave = tid / 32, lane = tid % 16, parity = (tid / 16) % 2;
    const int fr = (wave / 2) * 16, fc = (wave % 2) * 32;
    const int row = blockIdx.y * Side + fr + parity;
    const int col = blockIdx.x * Side + fc + lane;
    const int groups = k / group;
    float acc[2][8] = {};
    commit(panels[0], fetch(x, w, m, n, k, 0));
    __syncthreads();
    for (int g = 0; g < groups; ++g) {
        I8 lo = {}, hi = {};
        const float ws0 = col < n ? __half2float(sw[col * groups + g]) : 0.f;
        const float ws1 = col + 16 < n ? __half2float(sw[(col + 16) * groups + g]) : 0.f;
        for (int start = g * group; start < (g + 1) * group; start += Depth) {
            const int bank = (start / Depth) & 1;
            const bool more = start + Depth < k;
            PackedPair next{};
            if (more) next = fetch(x, w, m, n, k, start + Depth);
#pragma unroll
            for (int j = 0; j < Depth / 16; ++j) {
                const V16 a = panels[bank].a[fr + lane][j];
                const V16 b0 = panels[bank].b[fc + lane][j];
                const V16 b1 = panels[bank].b[fc + 16 + lane][j];
                lo = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b0, lo, false);
                hi = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b1, hi, false);
            }
            // This barrier also fences all reads from the old bank before
            // the following iteration reuses it. No waves exit on edge tiles.
            if (more) {
                commit(panels[bank ^ 1], next);
                __syncthreads();
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = row + 2 * i;
            const float s = r < m ? sx[r * groups + g] : 0.f;
            acc[0][i] = fmaf(float(lo[i]), s * ws0, acc[0][i]);
            acc[1][i] = fmaf(float(hi[i]), s * ws1, acc[1][i]);
        }
    }
    // Preserve the rank-ordered FP32 FMA chain and final BF16 conversion.
    for (int j = 0; j < rank; ++j) {
        const float u0 = col < n ? __bfloat162float(up[col * rank + j]) : 0.f;
        const float u1 = col + 16 < n ? __bfloat162float(up[(col + 16) * rank + j]) : 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = row + 2 * i;
            if (r < m) {
                const float d = tmp[r * rank + j];
                acc[0][i] = fmaf(d, u0, acc[0][i]);
                acc[1][i] = fmaf(d, u1, acc[1][i]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = row + 2 * i;
        if (r < m && col < n) y[size_t(r) * n + col] = __float2bfloat16(acc[0][i]);
        if (r < m && col + 16 < n) y[size_t(r) * n + col + 16] = __float2bfloat16(acc[1][i]);
    }
#endif
}
} // namespace

extern "C" int tela_video_pipeline(const int8_t* x, const float* sx, const uint8_t* w,
        const __half* sw, const float* tmp, const BF* up, BF* y, int m, int n, int k, int group, int rank) {
#ifndef TELA_GFX1100
    return int(hipErrorNotSupported);
#else
    if (m < 1 || m > 65535 || n < 1 || n > 28672 || k < 1 || k > 14336 ||
        (group != 64 && group != 128 && group != 256) || k % group || rank < 1 || rank > 64)
        return int(hipErrorInvalidValue);
    grouped_pipeline<<<dim3((n + 63) / 64, (m + 63) / 64), 256>>>(
        x, sx, w, sw, tmp, up, y, m, n, k, group, rank);
    return int(hipGetLastError());
#endif
}

namespace {
// Eight wave32s own 32x64 outputs each. Stage 32 channels at a time, so
// every lane fetches one vector from each input. Both panels fit in 24 KiB.
// With 16-byte fragments the padded stride costs a third of the allocation.
// Compact panels swap K fragments in alternating groups of four rows.
template<bool Compact> struct WidePanel {
    static constexpr int Pitch=Compact ? 2 : 3;
    V16 a[128][Pitch], b[128][Pitch];
    __device__ static __forceinline__ int slot(int row, int f) {
        return Compact ? (f ^ ((row/4)&1)) : f;
    }
};
// Reorder nibbles once on upload: packed byte j carries channels j and
// j+4 within one 8-channel run. Keep the full 4-bit payload and group order.
// Each K=32 panel is contiguous across the 128 output columns of a block.
__device__ __forceinline__ unsigned panel_word(unsigned x) {
    const unsigned a = (x & 0x0fu) | ((x & 0xf0u) << 4)
                     | ((x & 0x0f00u) << 8) | ((x & 0xf000u) << 12);
    const unsigned b = (x >> 16);
    const unsigned c = (b & 0x0fu) | ((b & 0xf0u) << 4)
                     | ((b & 0x0f00u) << 8) | ((b & 0xf000u) << 12);
    return a | (c << 4);
}
__global__ void pack_panels(const uint2* __restrict__ src, uint2* __restrict__ dst,
                            int n, int kr) {
    const int t = threadIdx.x, base = blockIdx.x * 128, row = base + t / 2;
    if (row >= n) return;
    const int tile = blockIdx.y * 2, f = t % 2;
    const uint2 word = src[row * kr + tile + f];
    // The last N tile has no padding in the stored weight.
    dst[base * kr + tile * min(n - base, 128) + t] =
        make_uint2(panel_word(word.x), panel_word(word.y));
}

// Each wave writes 64 outputs per row. Group the four scales read by
// one lane into an aligned eight-byte vector. A CTA owns one 64-column
// stripe, so the transposition can reuse the allocation in place.
using Half4 = _Float16 __attribute__((ext_vector_type(4)));
__global__ void pack_scales(unsigned short* sw, int groups) {
    __shared__ unsigned short src[64 * 56];
    const int count=64*groups, start=blockIdx.x*count;
    for(int i=threadIdx.x;i<count;i+=256)src[i]=sw[start+i];
    __syncthreads();
    for(int i=threadIdx.x;i<count;i+=256) {
        const int group=i/64, lane=(i%64)/4, col=lane+16*(i%4);
        sw[start+i]=src[col*groups+group];
    }
}

template<bool Packed, bool Compact>
__device__ __forceinline__ void wide_commit(WidePanel<Compact>& bank, V16 a, uint2 b) {
#if defined(__gfx1100__)
    const int r = threadIdx.x / 2, f = bank.slot(r,threadIdx.x % 2);
    unsigned x0, x1, x2, x3;
    if constexpr (Packed) {
        x0 = sign_nibbles(b.x); x1 = sign_nibbles(b.x >> 4);
        x2 = sign_nibbles(b.y); x3 = sign_nibbles(b.y >> 4);
    } else {
        expand8(b.x, x0, x1);
        expand8(b.y, x2, x3);
    }
    bank.a[r][f] = a;
    bank.b[r][f] = V16{int(x0), int(x1), int(x2), int(x3)};
#endif
}
// Vector loads retain the original rank-ordered FMA chain. A padded row
// or column may duplicate the final valid input because each output has its
// own accumulator and stores are individually guarded.
template<bool Vector, bool Packed = false, int Layout = 0, bool Compact = false>
__global__ __launch_bounds__(256) void video_wide(
        const V16* __restrict__ q, const float* __restrict__ sx,
        const uint2* __restrict__ codes, const __half* __restrict__ sw,
        const float* __restrict__ tmp, const BF* __restrict__ up,
        BF* __restrict__ output, int m, int n, int k, int group, int rank) {
#if defined(__gfx1100__)
    static_assert(!Compact || Layout==3);
    __shared__ WidePanel<Compact> panel[2];
    const int tid=threadIdx.x, wave=tid/32, lane=tid%16;
    const int row0=blockIdx.y*128, col0=blockIdx.x*128;
    const int fr=(wave/2)*32, fc=(wave%2)*64;
    const int row=row0+fr+(tid/16)%2, col=col0+fc+lane;
    const int kr=k/16, groups=Compact ? k/256 : k/group;
    static_assert(Layout == 0 || (Vector && Packed && (Layout >= 1 && Layout <= 3)));
    const int height = min(128, m - row0);
    // Each activation panel carries 32 consecutive channels per live row.
    // A tail duplicates only the final valid row, never adjacent storage.
    const int a = Layout ? row0 * kr + 2 * min(tid / 2, height - 1) + tid % 2
                         : (Vector ? min(row0+tid/2,m-1) : row0+tid/2)*kr+tid%2;
    const int width = min(128, n-col0);
    const int b = Packed ? col0*kr + 2*min(tid/2,width-1)+tid%2
                         : (Vector ? min(col0+tid/2,n-1) : col0+tid/2)*kr+tid%2;
    const bool has_a=Vector || row0+tid/2<m, has_b=Vector || col0+tid/2<n;
    float result[2][4][8]={};
    wide_commit<Packed>(panel[0],has_a?q[a]:V16{},has_b?codes[b]:uint2{});
    if constexpr (Compact) __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
    else __syncthreads();
    for(int g=0;g<groups;++g) {
        I8 sums[2][4]={};
        Half4 packed_scale;
        float lane_sx=0.f;
        if constexpr (Compact) {
            packed_scale=*reinterpret_cast<const Half4*>(sw+(col0+fc)*groups+g*64+lane*4);
            lane_sx=sx[row0*groups+g*height+min(fr+tid%32,height-1)];
            __builtin_amdgcn_sched_barrier(0);
        }
        const int size=Compact ? 256 : group;
#pragma unroll 1
        for(int p=0;p<size;p+=32) {
            const int current=(g*size+p)/16, bank=(current/2)&1;
            const bool more=current+2<kr;
            const int next=Vector ? min(current+2,kr-2) : current+2;
            const V16 next_a=(Vector || more) && has_a?q[a+(Layout ? next*height : next)]:V16{};
            const uint2 next_b=(Vector || more) && has_b?codes[b+(Packed ? next*width : next)]:uint2{};
#pragma unroll
            for(int f=0;f<2;++f) {
                const int slot=panel[bank].slot(lane,f);
                const V16 a0=panel[bank].a[fr+lane][slot], a1=panel[bank].a[fr+16+lane][slot];
#pragma unroll
                for(int j=0;j<4;++j) {
                    const V16 w=panel[bank].b[fc+16*j+lane][slot];
                    sums[0][j]=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,a0,true,w,sums[0][j],false);
                    sums[1][j]=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,a1,true,w,sums[1][j],false);
                }
            }
            if(Vector || more) {
                wide_commit<Packed>(panel[bank^1],next_a,next_b);
                if constexpr (Compact) __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
                else __syncthreads();
            }
        }
        float ws[4];
        if constexpr (Layout == 3) {
            // The half-wave reads 128 contiguous bytes. The wave covers
            // 32 rows; share their activation scales across all 64 columns.
            if constexpr (!Compact) {
                packed_scale=*reinterpret_cast<const Half4*>(sw+(col0+fc)*groups+g*64+lane*4);
                lane_sx=sx[row0*groups+g*height+min(fr+tid%32,height-1)];
            }
#pragma unroll
            for(int j=0;j<4;++j)ws[j]=float(packed_scale[j]);
        } else {
#pragma unroll
            for(int j=0;j<4;++j) {
                if constexpr (Vector) ws[j]=__half2float(sw[min(col+16*j,n-1)*groups+g]);
                else ws[j]=col+16*j<n?__half2float(sw[(col+16*j)*groups+g]):0.f;
            }
        }
#pragma unroll
        for(int i=0;i<2;++i) {
#pragma unroll
            for(int u=0;u<8;++u) {
                const int r=row+16*i+2*u;
                const float s = Layout == 3
                    ? __shfl(lane_sx,16*i+2*u+(tid/16)%2,32)
                    : Layout == 2
                    ? sx[row0 * groups + g * height + min(r - row0, height - 1)]
                    : (Vector ? sx[min(r,m-1)*groups+g] : (r<m?sx[r*groups+g]:0.f));
#pragma unroll
                for(int j=0;j<4;++j) result[i][j][u]=fmaf(float(sums[i][j][u]),s*ws[j],result[i][j][u]);
            }
        }
    }
    if constexpr (Vector) {
        using Down4 = float __attribute__((ext_vector_type(4)));
        using Up4 = unsigned short __attribute__((ext_vector_type(4)));
        for(int t=0;t<rank;t+=4) {
            Up4 us[4];
#pragma unroll
            for(int j=0;j<4;++j)
                us[j]=*reinterpret_cast<const Up4*>(up+min(col+16*j,n-1)*rank+t);
#pragma unroll
            for(int i=0;i<2;++i) {
#pragma unroll
                for(int u=0;u<8;++u) {
                    const int r=min(row+16*i+2*u,m-1);
                    const Down4 ds=*reinterpret_cast<const Down4*>(tmp+r*rank+t);
#pragma unroll
                    for(int j=0;j<4;++j) {
#pragma unroll
                        for(int v=0;v<4;++v) {
                            const float weight=__uint_as_float(unsigned(us[j][v])<<16);
                            result[i][j][u]=fmaf(ds[v],weight,result[i][j][u]);
                        }
                    }
                }
            }
        }
    } else {
        for(int t=0;t<rank;++t) {
            float us[4];
#pragma unroll
            for(int j=0;j<4;++j) us[j]=col+16*j<n?__bfloat162float(up[(col+16*j)*rank+t]):0.f;
#pragma unroll
            for(int i=0;i<2;++i) {
#pragma unroll
                for(int u=0;u<8;++u) {
                    const int r=row+16*i+2*u;
                    const float d=r<m?tmp[r*rank+t]:0.f;
#pragma unroll
                    for(int j=0;j<4;++j) result[i][j][u]=fmaf(d,us[j],result[i][j][u]);
                }
            }
        }
    }
#pragma unroll
    for(int i=0;i<2;++i) {
#pragma unroll
        for(int j=0;j<4;++j) {
#pragma unroll
            for(int u=0;u<8;++u) {
                const int r=row+16*i+2*u,c=col+16*j;
                if(r<m && c<n) output[size_t(r)*n+c]=__float2bfloat16(result[i][j][u]);
            }
        }
    }
#endif
}
}
extern "C" int tela_video_pack_panels(const uint2* src, uint2* dst, int n, int k) {
#ifndef TELA_GFX1100
    return int(hipErrorNotSupported);
#else
    if (!src || !dst || src == dst || n < 1 || n > 28672 || k < 64 || k > 14336 || k % 64)
        return int(hipErrorInvalidValue);
    pack_panels<<<dim3((n+127)/128,k/32),256>>>(src,dst,n,k/16);
    return int(hipGetLastError());
#endif
}

extern "C" int tela_video_pack_scales(unsigned short* sw, int n, int groups) {
#ifndef TELA_GFX1100
    return int(hipErrorNotSupported);
#else
    if (!sw || (uintptr_t(sw)&7u) || n<128 || n>28672 || n%128 || groups<1 || groups>56)
        return int(hipErrorInvalidValue);
    pack_scales<<<n/64,256>>>(sw,groups);
    return int(hipGetLastError());
#endif
}

extern "C" int tela_video_wide(const int8_t* x,const float* sx,const uint8_t* w,const __half* sw,
        const float* tmp,const BF* up,BF* y,int m,int n,int k,int group,int rank,int vector) {
#ifndef TELA_GFX1100
    return int(hipErrorNotSupported);
#else
    if(m<1 || m>65535 || n<1 || n>28672 || k<1 || k>14336 ||
       (group!=64 && group!=128 && group!=256) || k%group || rank<1 || rank>64) return int(hipErrorInvalidValue);
    const dim3 grid((n+127)/128,(m+127)/128);
    if(vector && rank%4) return int(hipErrorInvalidValue);
    if (vector < 0 || vector > 6 || (vector >= 3 && group != 256)) return int(hipErrorInvalidValue);
    if (vector >= 5 && (n%128 || (uintptr_t(sw)&7u))) return int(hipErrorInvalidValue);
    if (vector == 6) {
        video_wide<true,true,3,true><<<grid,256>>>(reinterpret_cast<const V16*>(x),sx,
            reinterpret_cast<const uint2*>(w),sw,tmp,up,y,m,n,k,group,rank);
    } else if (vector == 5) {
        video_wide<true,true,3><<<grid,256>>>(reinterpret_cast<const V16*>(x),sx,
            reinterpret_cast<const uint2*>(w),sw,tmp,up,y,m,n,k,group,rank);
    } else if (vector == 4) {
        video_wide<true,true,2><<<grid,256>>>(reinterpret_cast<const V16*>(x),sx,
            reinterpret_cast<const uint2*>(w),sw,tmp,up,y,m,n,k,group,rank);
    } else if (vector == 3) {
        video_wide<true,true,1><<<grid,256>>>(reinterpret_cast<const V16*>(x),sx,
            reinterpret_cast<const uint2*>(w),sw,tmp,up,y,m,n,k,group,rank);
    } else if(vector == 2) {
        video_wide<true,true><<<grid,256>>>(reinterpret_cast<const V16*>(x),sx,
            reinterpret_cast<const uint2*>(w),sw,tmp,up,y,m,n,k,group,rank);
    } else if(vector) {
        video_wide<true><<<grid,256>>>(reinterpret_cast<const V16*>(x),sx,
            reinterpret_cast<const uint2*>(w),sw,tmp,up,y,m,n,k,group,rank);
    } else {
        video_wide<false><<<grid,256>>>(reinterpret_cast<const V16*>(x),sx,
            reinterpret_cast<const uint2*>(w),sw,tmp,up,y,m,n,k,group,rank);
    }
    return int(hipGetLastError());
#endif
}
